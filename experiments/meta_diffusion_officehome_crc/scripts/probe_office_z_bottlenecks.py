"""Post-hoc held-out Office-Home encoder/transport/generator diagnosis.

This is exploratory, not checkpoint selection. The frozen 50k EMA checkpoint,
manifest, target query sets, CLIP and DINO instruments are unchanged. All
generation routes share initial DDIM noise. No output from this script is
inserted into the prespecified outer-test report.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "experiments/meta_diffusion_officehome_crc"
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent), str(REPO / "scripts")]

from diffusion.sampler import ddim_sample, make_eps_fn  # noqa: E402
from episodes.officehome import OfficeHomeLoader, load_officehome_split  # noqa: E402
from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein  # noqa: E402
from posthoc_controls import load_checkpoint  # noqa: E402
from semantic_repair_common import Instruments, sha256, write_json, grid  # noqa: E402

MANIFEST = ROOT / "officehome/manifests/officehome_manifest.json"
CHECKPOINT = (ROOT / "officehome/rerun_effective64/checkpoints/"
              "officehome_film_linear_seed12345_eff64_step50000.pt")
DEFAULT_OUT = ROOT / "officehome/semantic_bottleneck_probe_v1"
DEVICE = torch.device("cuda")


@torch.inference_mode()
def encoded_image_features(loader, encoder, ids: list[str]) -> dict[str, torch.Tensor]:
    result = {}
    for start in range(0, len(ids), 32):
        batch_ids = ids[start:start + 32]
        h = encoder.per_element(loader._fetch(batch_ids))
        result.update({key: value for key, value in zip(batch_ids, h)})
    return result


@torch.inference_mode()
def coordinate(encoder, cached: dict, ids: list[str]) -> torch.Tensor:
    h = torch.stack([cached[key] for key in ids])
    return encoder.pool_head(encoder._pool(h))


def retrieval_scores(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = torch.cdist(a.float(), b.float()).cpu()
    true = torch.arange(len(a))
    diagonal = d.diag()
    other = d.clone()
    other[true, true] = float("inf")
    ranks = (d < diagonal[:, None] - 1e-9).sum(1) + 1
    an = torch.nn.functional.normalize(a.float(), dim=1)
    bn = torch.nn.functional.normalize(b.float(), dim=1)
    cos = (an @ bn.T).cpu()
    cosine_ranks = (cos > cos.diag()[:, None] + 1e-9).sum(1) + 1
    return {
        "n_classes": len(a),
        "top1_l2": float((d.argmin(1) == true).float().mean()),
        "median_rank_l2": float(ranks.float().median()),
        "mean_same_l2": float(diagonal.mean()),
        "mean_nearest_other_l2": float(other.min(1).values.mean()),
        "mean_l2_margin_other_minus_same": float((other.min(1).values - diagonal).mean()),
        "top1_cosine": float((cos.argmax(1) == true).float().mean()),
        "median_rank_cosine": float(cosine_ranks.float().median()),
        "ranks_l2": ranks.tolist(),
        "ranks_cosine": cosine_ranks.tolist(),
    }


@torch.inference_mode()
def retrieval_probe(encoder, cached: dict, class_ids: dict, repeats: int, seed: int) -> list[dict]:
    rows = []
    for domain, size in (("Product", 10), ("Product", 16),
                         ("Clipart", 10), ("Clipart", 16)):
        eligible = [c for c, v in class_ids.items() if len(v[domain]) >= 2 * size]
        if len(eligible) < 2:
            continue
        for rep in range(repeats):
            first, second = [], []
            for ci, cls in enumerate(eligible):
                rng = np.random.default_rng([seed, 1 if domain == "Product" else 2,
                                             size, rep, ci])
                ids = np.asarray(class_ids[cls][domain], dtype=object)
                perm = rng.permutation(len(ids))
                a, b = ids[perm[:size]].tolist(), ids[perm[size:2*size]].tolist()
                assert set(a).isdisjoint(b)
                first.append(coordinate(encoder, cached, a))
                second.append(coordinate(encoder, cached, b))
            rows.append({"domain": domain, "support_per_set": size, "repeat": rep,
                         "classes": eligible,
                         **retrieval_scores(torch.stack(first), torch.stack(second))})
    # Additional cross-domain retrieval uses independent 10-image sets and all ten classes.
    for rep in range(repeats):
        first, second = [], []
        for ci, (cls, pools) in enumerate(class_ids.items()):
            rng = np.random.default_rng([seed, 3, rep, ci])
            p = np.asarray(pools["Product"], dtype=object)
            c = np.asarray(pools["Clipart"], dtype=object)
            first.append(coordinate(encoder, cached, p[rng.permutation(len(p))[:10]].tolist()))
            second.append(coordinate(encoder, cached, c[rng.permutation(len(c))[:10]].tolist()))
        rows.append({"domain": "Product_to_Clipart", "support_per_set": 10,
                     "repeat": rep, "classes": list(class_ids),
                     **retrieval_scores(torch.stack(first), torch.stack(second))})
    return rows


@torch.inference_mode()
def instrument_features(instruments: Instruments, x: torch.Tensor):
    ds, cs = [], []
    for start in range(0, len(x), 32):
        d, c = instruments.features(x[start:start + 32])
        ds.append(d.cpu()); cs.append(c.cpu())
    return torch.cat(ds), torch.cat(cs)


@torch.inference_mode()
def generate(model, z: torch.Tensor, n: int, steps: int, seed: int):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    chunks = []
    for start in range(0, n, 32):
        k = min(32, n - start)
        chunks.append(ddim_sample(model.schedule, make_eps_fn(model, z),
                                  (k, 3, 64, 64), DEVICE, steps, 0, g).cpu())
    return torch.cat(chunks)


def bootstrap(values: list[float], seed: int = 4321) -> dict:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return {"mean": float(x.mean()), "ci_lo": float(np.quantile(means, .025)),
            "ci_hi": float(np.quantile(means, .975))}


def summarize(rows: list[dict], retrieval: list[dict], snapshots: Path) -> dict:
    arms = sorted({r["route"] for r in rows})
    by_arm = {}
    for arm in arms:
        rr = [r for r in rows if r["route"] == arm]
        by_arm[arm] = {key: bootstrap([r[key] for r in rr]) for key in
                       ("sw", "mmd", "semantic_fraction", "semantic_top5_fraction",
                        "clipart_share", "feature_diversity")}
        by_arm[arm]["n_classes"] = len(rr)
    retr = {}
    for domain, size in sorted({(r["domain"], r["support_per_set"]) for r in retrieval}):
        rr = [r for r in retrieval if r["domain"] == domain and r["support_per_set"] == size]
        retr[f"{domain}_{size}"] = {
            "n_classes": rr[0]["n_classes"],
            "repeats": len(rr),
            "top1_l2_mean": float(np.mean([r["top1_l2"] for r in rr])),
            "top1_cosine_mean": float(np.mean([r["top1_cosine"] for r in rr])),
            "median_rank_l2": float(np.median([r["median_rank_l2"] for r in rr])),
            "l2_margin_mean": float(np.mean([r["mean_l2_margin_other_minus_same"] for r in rr])),
        }
    comparisons = {}
    for before, after in (("correct_transport_16", "source_direct_16"),
                          ("correct_transport_16", "target_direct_all"),
                          ("source_direct_16", "source_direct_32"),
                          ("source_direct_32", "source_direct_all"),
                          ("target_direct_10", "target_direct_all"),
                          ("correct_transport_16", "correct_transport_all")):
        pairs = [(next(r for r in rows if r["class"] == c and r["route"] == before),
                  next(r for r in rows if r["class"] == c and r["route"] == after))
                 for c in sorted({r["class"] for r in rows})]
        comparisons[f"{after}_vs_{before}"] = {
            "semantic_gain_after_minus_before": bootstrap(
                [b["semantic_fraction"] - a["semantic_fraction"] for a, b in pairs]),
            "sw_gain_before_minus_after": bootstrap([a["sw"] - b["sw"] for a, b in pairs]),
        }
    sensitivity = {}
    for arm in arms:
        ims, z = [], []
        for cls in sorted({r["class"] for r in rows}):
            record = torch.load(snapshots / f"{cls}_{arm}.pt", map_location="cpu", weights_only=True)
            ims.append(record["images"][:8].float())
            z.append(record["z"].float())
        pixel, coord = [], []
        for i, j in combinations(range(len(ims)), 2):
            pixel.append(float((ims[i] - ims[j]).abs().mean()))
            coord.append(float(torch.dist(z[i], z[j])))
        sensitivity[arm] = {"same_noise_between_class_pixel_mae_mean": float(np.mean(pixel)),
                            "between_class_z_l2_mean": float(np.mean(coord)),
                            "z_to_pixel_distance_correlation": float(np.corrcoef(coord, pixel)[0, 1])
                            if len(coord) >= 2 and np.std(coord) > 0 and np.std(pixel) > 0 else None}
    return {"generation": by_arm, "retrieval": retr, "paired_comparisons": comparisons,
            "same_noise_sensitivity": sensitivity}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--retrieval-repeats", type=int, default=20)
    ap.add_argument("--n-classes", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Office generation probe requires CUDA")
    split = load_officehome_split(str(MANIFEST))
    classes = split["split"]["test"][:args.n_classes]
    if len(classes) != args.n_classes or args.n_classes < 2:
        raise ValueError("Select 2--10 held-out classes")
    out = args.out.resolve()
    if out == DEFAULT_OUT.resolve() and args.n_classes != 10:
        raise ValueError("Use a separate --out directory for smoke subsets")
    if out.exists() and not args.resume:
        raise FileExistsError(f"Preserving prior diagnostic output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    snapshots = out / "snapshots"; snapshots.mkdir(exist_ok=True)
    config = {"checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256(CHECKPOINT),
              "manifest_sha256": sha256(MANIFEST), "classes": classes,
              "samples_per_class_route": args.samples, "ddim_steps": args.ddim_steps,
              "same_noise_seed": 78321, "retrieval_repeats": args.retrieval_repeats,
              "posthoc_exploratory": True,
              "source_support_rule": "frozen Product support order; 32 extends into frozen Product query only where support pool has <32; all includes all Product images",
              "target_support_rule": "frozen Clipart support order; all excludes 20 fixed Clipart query images"}
    config_path = out / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume config differs; use a new output directory")
    else:
        write_json(config_path, config)
    started = time.time()
    model, enc, tr, _, step, ema = load_checkpoint(str(CHECKPOINT), DEVICE)
    if step != 50000 or not ema:
        raise ValueError("Expected frozen 50k EMA checkpoint")
    loader = OfficeHomeLoader(split, "test", DEVICE, 64, 20260923)
    instruments = Instruments(split)
    class_ids = {}
    for cls in classes:
        p = split["pools"][f"test:{cls}"]
        product = list(p["product_support_pool"]) + list(p["product_query"])
        clipart = list(p["clipart_support_order"])
        assert len(product) == len(set(product)) >= 32
        assert len(clipart) == len(set(clipart)) >= 20
        assert set(clipart).isdisjoint(p["clipart_query"])
        class_ids[cls] = {"Product": product, "Clipart": clipart,
                          "Clipart_query": list(p["clipart_query"])}
    all_ids = list(dict.fromkeys(i for pools in class_ids.values()
                                 for domain in ("Product", "Clipart") for i in pools[domain]))
    cached = encoded_image_features(loader, enc, all_ids)
    test_ids = class_ids[classes[0]]["Product"][:16]
    with torch.inference_mode():
        direct = enc(loader._fetch(test_ids))
        cached_z = coordinate(enc, cached, test_ids)
        if not torch.allclose(direct, cached_z, atol=1e-5, rtol=1e-5):
            raise AssertionError("Cached h_psi pooling differs from direct encoder")
    retrieval_path = out / "retrieval.json"
    if retrieval_path.exists():
        retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))["rows"]
    else:
        retrieval = retrieval_probe(enc, cached, class_ids, args.retrieval_repeats, 20260923)
        write_json(retrieval_path, {"rows": retrieval, "coordinate_dim": int(direct.numel()),
                                    "classifier": "nearest independent class set in raw 16D z; L2 primary, cosine secondary"})
    print(f"retrieval complete: {len(retrieval)} rows", flush=True)
    rows = []
    for ci, cls in enumerate(classes):
        class_file = out / f"class_{cls}.json"
        if class_file.exists():
            if not args.resume:
                raise FileExistsError(class_file)
            rows.extend(json.loads(class_file.read_text(encoding="utf-8"))["rows"])
            continue
        p, c = class_ids[cls]["Product"], class_ids[cls]["Clipart"]
        zs16 = coordinate(enc, cached, p[:16]); zs32 = coordinate(enc, cached, p[:32])
        zsall = coordinate(enc, cached, p)
        zt10 = coordinate(enc, cached, c[:10]); ztall = coordinate(enc, cached, c)
        with torch.inference_mode():
            routes = {"source_direct_16": zs16, "source_direct_32": zs32,
                      "source_direct_all": zsall, "target_direct_10": zt10,
                      "target_direct_all": ztall,
                      "correct_transport_16": tr(zs16[None], None)[0],
                      "correct_transport_all": tr(zsall[None], None)[0]}
        ref_x = loader._fetch(class_ids[cls]["Clipart_query"])
        ref_dino, ref_clip = instrument_features(instruments, ref_x)
        label = split["class_names"].index(cls)
        real_pred = (ref_clip.to(DEVICE) @ instruments.text.T).argmax(1).cpu()
        real_semantic = float((real_pred == label).float().mean())
        class_rows = []
        for route, z in routes.items():
            path = snapshots / f"{cls}_{route}.pt"
            if path.exists():
                if not args.resume:
                    raise FileExistsError(path)
                prior = torch.load(path, map_location="cpu", weights_only=True)
                class_rows.append(prior["row"])
                continue
            x = generate(model, z, args.samples, args.ddim_steps, config["same_noise_seed"])
            df, cf = instrument_features(instruments, x)
            sim = cf.to(DEVICE) @ instruments.text.T
            pred = sim.argmax(1).cpu()
            ranks = (sim > sim[:, label:label+1]).sum(1).cpu() + 1
            row = {"class": cls, "route": route, "n": args.samples,
                   "z": z.detach().cpu().tolist(), "z_norm": float(z.norm()),
                   "source_n": {"source_direct_16": 16, "source_direct_32": 32,
                                "source_direct_all": len(p), "correct_transport_16": 16,
                                "correct_transport_all": len(p)}.get(route),
                   "target_n": {"target_direct_10": 10,
                                "target_direct_all": len(c)}.get(route),
                   "source_ids": p[:16] if route.endswith("_16") else
                                 p[:32] if route == "source_direct_32" else
                                 p if route in ("source_direct_all", "correct_transport_all") else [],
                   "target_ids": c[:10] if route == "target_direct_10" else
                                 c if route == "target_direct_all" else [],
                   "target_query_ids": class_ids[cls]["Clipart_query"],
                   "real_clipart_semantic_fraction": real_semantic,
                   "sw": float(sliced_wasserstein(df, ref_dino, 256,
                               generator=torch.Generator().manual_seed(4321))),
                   "mmd": float(energy_mmd(df, ref_dino)),
                   "semantic_fraction": float((pred == label).float().mean()),
                   "semantic_top5_fraction": float((ranks <= 5).float().mean()),
                   "semantic_median_rank": float(ranks.float().median()),
                   "clipart_share": float(instruments.domain.predict(df.numpy()).mean()),
                   "feature_diversity": float(torch.pdist(df).mean()),
                   "predicted_label_counts": dict(Counter(split["class_names"][i]
                                                   for i in pred.tolist()))}
            torch.save({"images": x.half(), "z": z.detach().cpu().float(),
                        "clip_features": cf.half(), "dino_features": df.half(),
                        "row": row}, path)
            class_rows.append(row)
            print(f"{cls:<12} {route:<20} id={row['semantic_fraction']:.3f} "
                  f"sw={row['sw']:.5f}", flush=True)
        write_json(class_file, {"class": cls, "rows": class_rows})
        rows.extend(class_rows)
        print(f"completed {ci+1}/{len(classes)} classes in {time.time()-started:.0f}s", flush=True)
    summary = summarize(rows, retrieval, snapshots)
    result = {"config": config, "elapsed_seconds": time.time()-started,
              "rows": rows, "retrieval_rows": retrieval, "summary": summary}
    if (out / "results.json").exists():
        raise FileExistsError("Preserving prior completed results")
    write_json(out / "results.json", result)
    panel_classes = classes[:5]
    titles = ["real Product", "real Clipart", "source 16", "source 32",
              "source all", "transport 16", "target 10", "target all"]
    panels = []
    for cls in panel_classes:
        pics = [loader._fetch(class_ids[cls]["Product"][:1])[0].cpu(),
                loader._fetch(class_ids[cls]["Clipart_query"][:1])[0].cpu()]
        for route in ("source_direct_16", "source_direct_32", "source_direct_all",
                      "correct_transport_16", "target_direct_10", "target_direct_all"):
            pics.append(torch.load(snapshots / f"{cls}_{route}.pt",
                                   map_location="cpu", weights_only=True)["images"][0].float())
        panels.append((cls, pics))
    grid(out / "generation_grid.png", panels, titles)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

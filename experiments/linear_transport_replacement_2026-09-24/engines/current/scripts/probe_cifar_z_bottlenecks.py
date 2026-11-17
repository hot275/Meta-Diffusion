"""Exploratory CIFAR counterpart to the Office-Home z-space bottleneck probe.

This does not alter checkpoint selection or the prespecified benchmark report.
The target pool is repartitioned post hoc: 200 corrupted images are available
as oracle support and the remaining 50 are held out for evaluation. The 20-shot
route uses only the original support reserve. Every generation route uses the
same held-out queries and paired initial DDIM noise.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from diffusion.sampler import ddim_sample, make_eps_fn
from domains.cifar100 import load_cifar100
from domains.corruptions import CORRUPTION_ID
from episodes.domainshift import DomainShiftLoader, load_domainshift
from evaluation.instruments import train_class_instrument
from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein
from posthoc_controls import load_checkpoint

CHECKPOINT = REPO / "checkpoints/a8_film_linear_step50000.pt"
SPLIT = REPO / "artifacts/cifar100_domainshift_c3.json"
DEFAULT_OUT = REPO / "artifacts/cifar_z_bottleneck_probe_v1"
DEVICE = torch.device("cuda")


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def z_of(encoder, loader, ids, corruption):
    stream = encoder.stream()
    for start in range(0, len(ids), 64):
        stream.add(loader._fetch(np.asarray(ids[start:start + 64], np.int32), corruption))
    return stream.finalize()


@torch.inference_mode()
def retrieval(encoder, loader, pools, repeats):
    rows = []
    for domain, size in (("clean", 10), ("clean", 16),
                         ("blurred", 10), ("blurred", 16),
                         ("clean_to_blurred", 10)):
        for rep in range(repeats):
            left, right = [], []
            for ci, (_, src, tgt, _) in enumerate(pools):
                rng = np.random.default_rng([20260923, rep, ci, size,
                                             {"clean": 1, "blurred": 2,
                                              "clean_to_blurred": 3}[domain]])
                if domain == "clean_to_blurred":
                    a = rng.permutation(src)[:size].tolist()
                    b = rng.permutation(tgt)[:size].tolist()
                    ca, cb = None, "gaussian_blur"
                else:
                    ids = src if domain == "clean" else tgt
                    shuffled = rng.permutation(ids).tolist()
                    a, b = shuffled[:size], shuffled[size:2 * size]
                    assert not set(a).intersection(b)
                    ca = cb = None if domain == "clean" else "gaussian_blur"
                left.append(z_of(encoder, loader, a, ca))
                right.append(z_of(encoder, loader, b, cb))
            aa, bb = torch.stack(left), torch.stack(right)
            dist = torch.cdist(aa.float(), bb.float()).cpu()
            sim = torch.nn.functional.normalize(aa.float(), dim=1) @ torch.nn.functional.normalize(bb.float(), dim=1).T
            true = torch.arange(len(pools))
            other = dist.clone(); other[true, true] = float("inf")
            rows.append({"domain": domain, "set_size": size, "repeat": rep,
                         "top1_l2": float((dist.argmin(1) == true).float().mean()),
                         "top1_cosine": float((sim.cpu().argmax(1) == true).float().mean()),
                         "same_l2": float(dist.diag().mean()),
                         "nearest_other_l2": float(other.min(1).values.mean())})
    return rows


@torch.inference_mode()
def generate(model, z, n, steps, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    chunks = []
    for start in range(0, n, 32):
        k = min(32, n - start)
        chunks.append(ddim_sample(model.schedule, make_eps_fn(model, z),
                                  (k, 3, 32, 32), DEVICE, steps, 0, g,
                                  clip_x0=1.0).cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def instrument(model, x):
    feat, pred = [], []
    for start in range(0, len(x), 128):
        batch = x[start:start + 128].to(DEVICE)
        feat.append(model.features(batch).cpu())
        pred.append(model(batch).argmax(1).cpu())
    return torch.cat(feat), torch.cat(pred)


def mean_ci(values):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(814)
    boot = a[rng.integers(len(a), size=(10000, len(a)))].mean(1)
    return {"mean": float(a.mean()), "ci95": [float(np.quantile(boot, .025)),
                                               float(np.quantile(boot, .975))]}


def summarize(rows, retr, snapshots):
    arms = sorted({r["route"] for r in rows})
    gen = {arm: {key: mean_ci([r[key] for r in rows if r["route"] == arm])
                 for key in ("semantic_fraction", "sw", "mmd")}
           for arm in arms}
    ret = {}
    for domain, size in sorted({(r["domain"], r["set_size"]) for r in retr}):
        group = [r for r in retr if r["domain"] == domain and r["set_size"] == size]
        ret[f"{domain}_{size}"] = {"n_classes": len({r["class"] for r in rows}),
                                    "top1_l2": float(np.mean([r["top1_l2"] for r in group])),
                                    "top1_cosine": float(np.mean([r["top1_cosine"] for r in group])),
                                    "margin": float(np.mean([r["nearest_other_l2"] - r["same_l2"] for r in group]))}
    comparisons = {}
    classes = sorted({r["class"] for r in rows})
    for a, b in (("correct_transport_16", "source_direct_16"),
                 ("correct_transport_16", "target_direct_200"),
                 ("target_direct_20", "target_direct_200"),
                 ("source_direct_16", "source_direct_32"),
                 ("source_direct_32", "source_direct_300")):
        def val(cls, arm, metric):
            return next(r[metric] for r in rows if r["class"] == cls and r["route"] == arm)
        comparisons[f"{b}_vs_{a}"] = {
            "semantic_after_minus_before": mean_ci([val(c, b, "semantic_fraction") -
                                                     val(c, a, "semantic_fraction") for c in classes]),
            "sw_before_minus_after": mean_ci([val(c, a, "sw") - val(c, b, "sw") for c in classes])}
    sensitivity = {}
    for arm in arms:
        images, coords = [], []
        for cls in classes:
            saved = torch.load(snapshots / f"{cls}_{arm}.pt", map_location="cpu", weights_only=True)
            images.append(saved["images"][:8].float())
            coords.append(saved["z"].float())
        pix, zdist = [], []
        for i, j in combinations(range(len(classes)), 2):
            pix.append(float((images[i] - images[j]).abs().mean()))
            zdist.append(float(torch.dist(coords[i], coords[j])))
        sensitivity[arm] = {"same_noise_between_class_pixel_mae": float(np.mean(pix)),
                            "z_to_pixel_distance_correlation": float(np.corrcoef(zdist, pix)[0, 1])
                            if len(pix) >= 2 and np.std(pix) and np.std(zdist) else None}
    return {"generation": gen, "retrieval": ret,
            "paired_comparisons": comparisons, "same_noise_sensitivity": sensitivity}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-classes", type=int, default=20)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--retrieval-repeats", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.n_classes < 2 or args.n_classes > 20:
        raise ValueError("n_classes must be 2--20")
    if args.out.resolve() == DEFAULT_OUT.resolve() and args.n_classes != 20:
        raise ValueError("Use a separate --out for smoke runs")
    out = args.out.resolve()
    if out.exists() and not args.resume:
        raise FileExistsError(f"Preserving prior output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    snapshots = out / "snapshots"; snapshots.mkdir(exist_ok=True)
    torch.manual_seed(20260923)
    model, encoder, transport, _, step, ema = load_checkpoint(str(CHECKPOINT), DEVICE)
    if step != 50000 or not ema:
        raise ValueError("Expected frozen EMA 50k checkpoint")
    split = load_domainshift(str(SPLIT))
    raw = load_cifar100()
    loader = DomainShiftLoader(raw, split, "test", device=DEVICE)
    fids = split.fine_ids("test")[:args.n_classes]
    pools = []
    for fid in fids:
        cs = split.classes[fid]
        src = cs.src_support.tolist()
        target = cs.tgt_support_reserve.tolist() + cs.tgt_query[:180].tolist()
        evaluation = cs.tgt_query[180:].tolist()
        assert len(src) == 300 and len(target) == 200 and len(evaluation) == 50
        assert not set(target).intersection(evaluation)
        pools.append((fid, src, target, evaluation))
    config = {"checkpoint": str(CHECKPOINT), "split": str(SPLIT), "classes": fids,
              "samples_per_class_route": args.samples, "ddim_steps": args.ddim_steps,
              "retrieval_repeats": args.retrieval_repeats, "same_noise_seed": 78321,
              "target_support_rule": "original reserve20 plus first180 target queries (200); remaining50 queries held out for every route",
              "posthoc_exploratory": True}
    cp = out / "config.json"
    if cp.exists():
        if json.loads(cp.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume config mismatch")
    else:
        write_json(cp, config)
    rp = out / "retrieval.json"
    if rp.exists():
        retr = json.loads(rp.read_text(encoding="utf-8"))
    else:
        retr = retrieval(encoder, loader, pools, args.retrieval_repeats)
        write_json(rp, retr)
    print(f"retrieval complete: {len(retr)} rows", flush=True)
    torch.manual_seed(20260923)
    classifier, info = train_class_instrument(raw, split, "test", DEVICE,
                                              verbose=False)
    print(f"real-image classifier ceiling: clean={info['acc_fine']['clean']:.3f}, "
          f"blurred={info['acc_fine']['gaussian_blur']:.3f}", flush=True)
    classifier.eval()
    rows = []
    relation = torch.tensor(CORRUPTION_ID["gaussian_blur"], device=DEVICE)
    for fid, src, target, evaluation in pools:
        class_path = out / f"class_{fid}.json"
        if class_path.exists() and args.resume:
            rows += json.loads(class_path.read_text(encoding="utf-8"))
            continue
        with torch.inference_mode():
            zs16 = z_of(encoder, loader, src[:16], None)
            zs32 = z_of(encoder, loader, src[:32], None)
            zs300 = z_of(encoder, loader, src, None)
            zt20 = z_of(encoder, loader, target[:20], "gaussian_blur")
            zt200 = z_of(encoder, loader, target, "gaussian_blur")
            routes = {"source_direct_16": zs16, "source_direct_32": zs32,
                      "source_direct_300": zs300, "target_direct_20": zt20,
                      "target_direct_200": zt200,
                      "correct_transport_16": transport(zs16, relation),
                      "correct_transport_300": transport(zs300, relation)}
            ref = loader._fetch(np.asarray(evaluation, np.int32), "gaussian_blur")
            ref_feat, ref_pred = instrument(classifier, ref)
        truth = info["fine_to_row"][fid]
        class_rows = []
        for arm, z in routes.items():
            sp = snapshots / f"{fid}_{arm}.pt"
            if sp.exists() and args.resume:
                class_rows.append(torch.load(sp, map_location="cpu", weights_only=True)["row"])
                continue
            x = generate(model, z, args.samples, args.ddim_steps, config["same_noise_seed"])
            feat, pred = instrument(classifier, x)
            row = {"class": fid, "name": split.fine_names[fid], "route": arm,
                   "semantic_fraction": float((pred == truth).float().mean()),
                   "real_semantic_fraction": float((ref_pred == truth).float().mean()),
                   "sw": float(sliced_wasserstein(feat, ref_feat, 256,
                               generator=torch.Generator().manual_seed(4321))),
                   "mmd": float(energy_mmd(feat, ref_feat)),
                   "z": z.detach().cpu().tolist()}
            torch.save({"images": x.half(), "z": z.detach().cpu().float(), "row": row}, sp)
            class_rows.append(row)
            print(f"{split.fine_names[fid]:<17} {arm:<24} id={row['semantic_fraction']:.3f}", flush=True)
        write_json(class_path, class_rows)
        rows += class_rows
    result = {"config": config, "instrument_acc_fine": info["acc_fine"],
              "retrieval_rows": retr, "rows": rows,
              "summary": summarize(rows, retr, snapshots)}
    result_path = out / "results.json"
    if result_path.exists():
        raise FileExistsError("Preserving completed results")
    write_json(result_path, result)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

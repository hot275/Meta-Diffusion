"""Frozen Office-Home priority-3/4/5 diagnostics; historical runs stay untouched."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(Path(__file__).resolve().parent)]

from diffusion.forward import q_sample
from diffusion.sampler import ddim_sample, make_eps_fn
from episodes.officehome import OfficeHomeLoader, load_officehome_split
from posthoc_controls import load_checkpoint
from semantic_repair_common import Instruments, MANIFEST, BASE, sha256, write_json

DEVICE = torch.device("cuda")
DEFAULT_OUT = REPO / "experiments/meta_diffusion_officehome_crc/officehome/priority_diagnostics_v1"


def class_pools(split, loader, which):
    out = {}
    for ci, cls in enumerate(split["split"][which]):
        if which == "test":
            p = split["pools"][f"test:{cls}"]
            src = list(p["product_support_pool"])
            tgt = list(p["clipart_support_order"])
            query = list(p["clipart_query"])
        else:
            label = split["class_names"].index(cls)
            src = [r[0] for r in loader.records if r[1] == "Product" and r[2] == label]
            clip = [r[0] for r in loader.records if r[1] == "Clipart" and r[2] == label]
            rng = np.random.default_rng([20260924, ci])
            clip = np.asarray(clip, dtype=object)[rng.permutation(len(clip))].tolist()
            query, tgt = clip[:20], clip[20:]
        if len(src) < 16 or len(tgt) < 10 or len(query) != 20:
            raise ValueError(f"Insufficient disjoint support/query: {which}:{cls}")
        if set(tgt) & set(query):
            raise AssertionError("Target support/query overlap")
        out[cls] = dict(source=src, target=tgt, query=query)
    return out


@torch.inference_mode()
def z_of(enc, loader, ids):
    stream = enc.stream()
    for start in range(0, len(ids), 32):
        stream.add(loader._fetch(ids[start:start + 32]))
    return stream.finalize()


def retrieval_stats(query, targets):
    n = len(query)
    d = torch.cdist(query.float(), targets.float()).cpu()
    cos = (torch.nn.functional.normalize(query.float(), dim=1) @
           torch.nn.functional.normalize(targets.float(), dim=1).T).cpu()
    true = torch.arange(n)
    other_d = d.clone(); other_d[true, true] = float("inf")
    other_c = cos.clone(); other_c[true, true] = -float("inf")
    return dict(top1_l2=float((d.argmin(1) == true).float().mean()),
                top1_cosine=float((cos.argmax(1) == true).float().mean()),
                l2_margin_other_minus_same=float((other_d.min(1).values - d.diag()).mean()),
                cosine_margin_same_minus_other=float((cos.diag() - other_c.max(1).values).mean()),
                l2_correct=(d.argmin(1) == true).tolist(),
                cosine_correct=(cos.argmax(1) == true).tolist())


def ci(xs, seed=141):
    a = np.asarray(xs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    b = a[rng.integers(0, len(a), size=(10000, len(a)))].mean(1)
    return dict(mean=float(a.mean()), ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))])


@torch.inference_mode()
def retrieve(enc, tr, loader, pools, repeats):
    classes = list(pools)
    rows = []
    for rep in range(repeats):
        source, target = [], []
        for i, cls in enumerate(classes):
            p = pools[cls]
            rng = np.random.default_rng([20260924, rep, i, 1])
            source_ids = rng.choice(p["source"], 16, replace=False).tolist()
            target_ids = rng.choice(p["target"], min(32, len(p["target"])), replace=False).tolist()
            source.append(z_of(enc, loader, source_ids))
            target.append(z_of(enc, loader, target_ids))
        zs, zt = torch.stack(source), torch.stack(target)
        wrong = torch.roll(zs, shifts=1, dims=0)
        routes = dict(source_direct=zs, correct_transport=tr(zs, None),
                      wrong_source_transport=tr(wrong, None),
                      relation_only=tr(torch.zeros_like(zs), None))
        for name, q in routes.items():
            rows.append(dict(repeat=rep, route=name, classes=classes,
                             source_support=16, target_support="min(32, available)",
                             **retrieval_stats(q, zt)))
    summary = {name: {key: ci([r[key] for r in rows if r["route"] == name])
                      for key in ("top1_l2", "top1_cosine", "l2_margin_other_minus_same",
                                  "cosine_margin_same_minus_other")}
               for name in sorted({r["route"] for r in rows})}
    return dict(rows=rows, summary=summary)


@torch.inference_mode()
def timestep_probe(model, enc, loader, pools, which):
    classes = list(pools)
    rows = []
    tmax = model.schedule.n_steps
    edges = np.linspace(0, tmax, 6, dtype=int)
    for i, cls in enumerate(classes):
        correct = z_of(enc, loader, pools[cls]["target"])
        wrong_class = classes[(i + 1) % len(classes)]
        wrong = z_of(enc, loader, pools[wrong_class]["target"])
        x0 = loader._fetch(pools[cls]["query"])
        for b in range(5):
            g = torch.Generator(device=DEVICE).manual_seed(20260924 + 1000 * i + b + (0 if which == "train" else 100000))
            t = torch.randint(int(edges[b]), int(edges[b + 1]), (len(x0),), device=DEVICE, generator=g)
            eps = torch.randn(x0.shape, device=DEVICE, generator=g)
            noisy = q_sample(model.schedule, x0, t=t, eps=eps)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ec, ew = model.eps_hat_many(noisy.x_t, t, [correct, wrong])
            lc = (ec.float() - eps).square().flatten(1).mean(1)
            lw = (ew.float() - eps).square().flatten(1).mean(1)
            rows.append(dict(split=which, **{"class": cls}, wrong_class=wrong_class,
                             bin=b, timestep_range=[int(edges[b]), int(edges[b + 1])-1],
                             n_images=len(x0), delta_wrong_minus_correct=float((lw-lc).mean()),
                             correct_mse=float(lc.mean()), wrong_mse=float(lw.mean())))
        print(f"time bins {which} {i+1}/{len(classes)}", flush=True)
    summary = {str(b): {key: ci([r[key] for r in rows if r["bin"] == b])
                        for key in ("delta_wrong_minus_correct", "correct_mse", "wrong_mse")}
               for b in range(5)}
    return dict(rows=rows, summary=summary)


@torch.inference_mode()
def direct_generation(model, enc, loader, instruments, split, pools, which, out, samples, steps):
    rows = []
    d = out / "direct_target_classes" / which
    d.mkdir(parents=True, exist_ok=True)
    for i, cls in enumerate(pools):
        path = d / f"{cls}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        p = pools[cls]
        z = z_of(enc, loader, p["target"])
        real = loader._fetch(p["query"])
        refs, _ = instruments.features(real)
        chunks = []
        g = torch.Generator(device=DEVICE).manual_seed(78321)
        for start in range(0, samples, 32):
            n = min(32, samples-start)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                chunks.append(ddim_sample(model.schedule, make_eps_fn(model, z),
                                          (n, 3, 64, 64), DEVICE, steps, 0, g).cpu())
        generated = torch.cat(chunks)
        metrics = instruments.metrics(generated, refs, split["class_names"].index(cls))
        real_clip = instruments.features(real)[1]
        real_pred = (real_clip @ instruments.text.T).argmax(1)
        row = dict(split=which, **{"class": cls}, target_support_n=len(p["target"]),
                   query_n=len(p["query"]), generated_n=samples, ddim_steps=steps,
                   real_semantic_fraction=float((real_pred == split["class_names"].index(cls)).float().mean()),
                   target_support_ids=p["target"], query_ids=p["query"], **metrics)
        write_json(path, row)
        rows.append(row)
        print(f"direct target {which} {i+1}/{len(pools)} {cls}: identity={metrics['semantic_fraction']:.3f}", flush=True)
    summary = {key: ci([r[key] for r in rows]) for key in
               ("semantic_fraction", "real_semantic_fraction", "sw", "mmd", "clipart_share", "feature_diversity")}
    return dict(rows=rows, summary=summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--phase", choices=("retrieval", "timestep", "generation", "all"), default="all")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--retrieval-repeats", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.out.resolve() == DEFAULT_OUT.resolve() and args.smoke:
        raise ValueError("Smoke results require separate output")
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(checkpoint=str(BASE), checkpoint_sha256=sha256(BASE), manifest_sha256=sha256(MANIFEST),
               phases="office priority 3/4/5", samples=args.samples, ddim_steps=args.ddim_steps,
               retrieval_repeats=args.retrieval_repeats, smoke=args.smoke,
               note="Post-hoc exploratory; training-class query images may have been seen during original meta-training")
    cp = out / "config.json"
    if cp.exists() and json.loads(cp.read_text(encoding="utf-8")) != cfg:
        raise ValueError("Existing output config mismatch")
    if not cp.exists(): write_json(cp, cfg)
    split = load_officehome_split(str(MANIFEST))
    model, enc, tr, _, step, ema = load_checkpoint(str(BASE), DEVICE)
    if step != 50000 or not ema: raise ValueError("Expected frozen 50k EMA checkpoint")
    todo = ("retrieval", "timestep", "generation") if args.phase == "all" else (args.phase,)
    test_loader = OfficeHomeLoader(split, "test", DEVICE, 64, 20260924)
    test_pools = class_pools(split, test_loader, "test")
    train_loader = None; train_pools = None
    if "retrieval" in todo:
        path = out / "transported_retrieval.json"
        if not path.exists():
            data = retrieve(enc, tr, test_loader,
                            dict(list(test_pools.items())[:2]) if args.smoke else test_pools,
                            2 if args.smoke else args.retrieval_repeats)
            write_json(path, data)
    if "timestep" in todo or "generation" in todo:
        # The frozen loader already holds every decoded image; _fetch is split-agnostic.
        train_loader = test_loader
        train_pools = class_pools(split, train_loader, "train")
        if args.smoke:
            train_pools = dict(list(train_pools.items())[:2]); test_pools = dict(list(test_pools.items())[:2])
    if "timestep" in todo:
        for which, loader, pools in (("train", train_loader, train_pools), ("test", test_loader, test_pools)):
            path = out / f"timestep_{which}.json"
            if not path.exists(): write_json(path, timestep_probe(model, enc, loader, pools, which))
    if "generation" in todo:
        instruments = Instruments(split)
        for which, loader, pools in (("train", train_loader, train_pools), ("test", test_loader, test_pools)):
            path = out / f"direct_target_{which}.json"
            if not path.exists():
                data = direct_generation(model, enc, loader, instruments, split, pools, which,
                                         out, args.samples, args.ddim_steps)
                write_json(path, data)
    print(f"Completed phase {args.phase}: {out}", flush=True)


if __name__ == "__main__":
    main()

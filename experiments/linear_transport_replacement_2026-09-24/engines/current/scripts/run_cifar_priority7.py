"""Frozen CIFAR Priority-7 diagnostics, separate from the headline evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
os.environ.setdefault("HF_HOME", str(REPO / ".hf-office-crc"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from diffusion.forward import q_sample
from diffusion.sampler import ddim_sample, make_eps_fn
from domains.cifar100 import load_cifar100
from domains.corruptions import CORRUPTION_ID
from episodes.domainshift import DomainShiftLoader, load_domainshift
from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein
from posthoc_controls import load_checkpoint

CHECKPOINT = REPO / "checkpoints/a8_film_linear_step50000.pt"
SPLIT = REPO / "artifacts/cifar100_domainshift_c3.json"
DEFAULT_OUT = REPO / "artifacts/cifar_priority7_v1"
DEVICE = torch.device("cuda")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ci(xs, seed=140):
    a = np.asarray(xs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    b = a[rng.integers(0, len(a), size=(10000, len(a)))].mean(1)
    return dict(mean=float(a.mean()), ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))])


def pools_for(split, which, limit=None):
    out = {}
    fids = split.fine_ids(which)
    if limit: fids = fids[:limit]
    for fid in fids:
        c = split.classes[fid]
        src = c.src_support.astype(np.int32)
        target = np.concatenate([c.tgt_support_reserve, c.tgt_query[:180]]).astype(np.int32)
        query = c.tgt_query[180:].astype(np.int32)
        if not (len(src) == 300 and len(target) == 200 and len(query) == 50):
            raise AssertionError("Unexpected frozen CIFAR pool sizes")
        if set(target.tolist()) & set(query.tolist()):
            raise AssertionError("Target support/query overlap")
        out[fid] = dict(source=src, target=target, query=query)
    return out


@torch.inference_mode()
def elements(enc, loader, ids, corruption):
    chunks = []
    for start in range(0, len(ids), 128):
        chunks.append(enc.per_element(loader._fetch(ids[start:start+128], corruption)))
    return torch.cat(chunks)


def coord(enc, h):
    return enc.pool_head(enc._pool(h))


def retrieval_stats(q, target):
    n = len(q)
    d = torch.cdist(q.float(), target.float()).cpu()
    cos = (F.normalize(q.float(), dim=1) @ F.normalize(target.float(), dim=1).T).cpu()
    true = torch.arange(n)
    other_d = d.clone(); other_d[true, true] = float("inf")
    other_c = cos.clone(); other_c[true, true] = -float("inf")
    return dict(top1_l2=float((d.argmin(1) == true).float().mean()),
                top1_cosine=float((cos.argmax(1) == true).float().mean()),
                l2_margin_other_minus_same=float((other_d.min(1).values-d.diag()).mean()),
                cosine_margin_same_minus_other=float((cos.diag()-other_c.max(1).values).mean()))


@torch.inference_mode()
def retrieval(enc, tr, loader, pools, relation, repeats):
    classes = list(pools)
    source_h = {fid: elements(enc, loader, pools[fid]["source"], None) for fid in classes}
    target_h = {fid: elements(enc, loader, pools[fid]["target"], relation) for fid in classes}
    rid = torch.tensor(CORRUPTION_ID[relation], device=DEVICE)
    rows = []
    for rep in range(repeats):
        sources, targets = [], []
        for i, fid in enumerate(classes):
            rng = np.random.default_rng([20260924, rep, i, CORRUPTION_ID[relation]])
            s = torch.as_tensor(rng.choice(300, 64, replace=False), device=DEVICE)
            t = torch.as_tensor(rng.choice(200, 64, replace=False), device=DEVICE)
            sources.append(coord(enc, source_h[fid].index_select(0, s)))
            targets.append(coord(enc, target_h[fid].index_select(0, t)))
        zs, zt = torch.stack(sources), torch.stack(targets)
        routes = dict(source_direct=zs,
                      correct_transport=tr(zs, rid.expand(len(classes))),
                      wrong_source_transport=tr(torch.roll(zs, 1, 0), rid.expand(len(classes))),
                      relation_only=tr(torch.zeros_like(zs), rid.expand(len(classes))))
        for name, q in routes.items():
            rows.append(dict(relation=relation, repeat=rep, route=name, classes=classes,
                             source_support=64, target_support=64, **retrieval_stats(q, zt)))
    summary = {name: {key: ci([r[key] for r in rows if r["route"] == name])
                      for key in ("top1_l2", "top1_cosine", "l2_margin_other_minus_same",
                                  "cosine_margin_same_minus_other")}
               for name in sorted({r["route"] for r in rows})}
    return dict(rows=rows, summary=summary)


@torch.inference_mode()
def timestep_probe(model, enc, loader, pools, relation, which):
    classes = list(pools)
    target_z = {fid: coord(enc, elements(enc, loader, pools[fid]["target"], relation)) for fid in classes}
    edges = np.linspace(0, model.schedule.n_steps, 6, dtype=int)
    rows = []
    for i, fid in enumerate(classes):
        wrong_fid = classes[(i+1) % len(classes)]
        x0 = loader._fetch(pools[fid]["query"], relation)
        for b in range(5):
            g = torch.Generator(device=DEVICE).manual_seed(20260924 + i*1000 + b + CORRUPTION_ID[relation]*100000)
            t = torch.randint(int(edges[b]), int(edges[b+1]), (len(x0),), device=DEVICE, generator=g)
            eps = torch.randn(x0.shape, device=DEVICE, generator=g)
            noisy = q_sample(model.schedule, x0, t=t, eps=eps)
            lc, lw = [], []
            for start in range(0, len(x0), 25):
                stop = min(start+25, len(x0))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ec, ew = model.eps_hat_many(noisy.x_t[start:stop], t[start:stop],
                                                [target_z[fid], target_z[wrong_fid]])
                lc.append((ec.float()-eps[start:stop]).square().flatten(1).mean(1))
                lw.append((ew.float()-eps[start:stop]).square().flatten(1).mean(1))
            lc, lw = torch.cat(lc), torch.cat(lw)
            rows.append(dict(split=which, class_id=fid, wrong_class_id=wrong_fid,
                             relation=relation, bin=b,
                             timestep_range=[int(edges[b]), int(edges[b+1])-1], n_images=len(x0),
                             delta_wrong_minus_correct=float((lw-lc).mean()),
                             correct_mse=float(lc.mean()), wrong_mse=float(lw.mean())))
        print(f"CIFAR time bins {which}/{relation} {i+1}/{len(classes)}", flush=True)
    summary = {str(b): {key: ci([r[key] for r in rows if r["bin"] == b])
                        for key in ("delta_wrong_minus_correct", "correct_mse", "wrong_mse")}
               for b in range(5)}
    return dict(rows=rows, summary=summary)


class DinoInstrument:
    """Frozen common feature space and clean-source class prototypes for all 80 classes."""
    def __init__(self, loader, pools):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
        self.model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(DEVICE).eval()
        self.classes = list(pools)
        proto = []
        for i, fid in enumerate(self.classes):
            x = loader._fetch(pools[fid]["source"][:20], None)
            proto.append(F.normalize(self.features(x).mean(0), dim=0))
            if (i+1) % 20 == 0: print(f"DINO prototypes {i+1}/{len(self.classes)}", flush=True)
        self.prototypes = torch.stack(proto)

    @torch.inference_mode()
    def features(self, x):
        feats = []
        for start in range(0, len(x), 64):
            ims = [Image.fromarray(((v.detach().float().clamp(-1,1)+1)*127.5).byte()
                                   .permute(1,2,0).cpu().numpy()) for v in x[start:start+64]]
            pixels = self.processor(images=ims, return_tensors="pt")["pixel_values"].to(DEVICE)
            feats.append(F.normalize(self.model(pixel_values=pixels).last_hidden_state[:,0].float(), dim=1).cpu())
        return torch.cat(feats)

    def pred(self, feats):
        return (feats.to(DEVICE) @ self.prototypes.to(DEVICE).T).argmax(1).cpu()


@torch.inference_mode()
def generation(model, enc, loader, instrument, split, pools, which, relation, out, samples, steps):
    rows = []
    for i, fid in enumerate(pools):
        path = out / "direct_target_classes" / which / relation / f"{fid}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        p = pools[fid]
        z = coord(enc, elements(enc, loader, p["target"], relation))
        real = loader._fetch(p["query"], relation)
        real_feat = instrument.features(real)
        truth = instrument.classes.index(fid)
        real_acc = float((instrument.pred(real_feat) == truth).float().mean())
        g = torch.Generator(device=DEVICE).manual_seed(78321)
        chunks = []
        for start in range(0, samples, 32):
            n = min(32, samples-start)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                chunks.append(ddim_sample(model.schedule, make_eps_fn(model, z),
                                          (n, 3, 32, 32), DEVICE, steps, 0, g, clip_x0=1.0).cpu())
        generated = torch.cat(chunks)
        gen_feat = instrument.features(generated)
        row = dict(split=which, class_id=fid, name=split.fine_names[fid], relation=relation,
                   target_support_n=200, target_query_n=50, generated_n=samples,
                   target_support_ids=p["target"].tolist(), target_query_ids=p["query"].tolist(),
                   semantic_fraction=float((instrument.pred(gen_feat) == truth).float().mean()),
                   real_semantic_fraction=real_acc,
                   sw=float(sliced_wasserstein(gen_feat, real_feat, 256,
                            generator=torch.Generator().manual_seed(4321))),
                   mmd=float(energy_mmd(gen_feat, real_feat)))
        write_json(path, row)
        rows.append(row)
        print(f"CIFAR direct target {which}/{relation} {i+1}/{len(pools)} id={row['semantic_fraction']:.3f}", flush=True)
    return dict(rows=rows, summary={key: ci([r[key] for r in rows]) for key in
                                    ("semantic_fraction", "real_semantic_fraction", "sw", "mmd")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--phase", choices=("retrieval", "timestep", "generation", "all"), default="all")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--retrieval-repeats", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if args.smoke and args.out.resolve() == DEFAULT_OUT.resolve():
        raise ValueError("Smoke output must be separate")
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(checkpoint=str(CHECKPOINT), checkpoint_sha256=sha256(CHECKPOINT),
               split=str(SPLIT), split_sha256=sha256(SPLIT),
               relations=["gaussian_blur", "gaussian_noise", "contrast"],
               direct_target_support=200, target_eval_query=50,
               source_retrieval_support=64, target_retrieval_support=64,
               retrieval_repeats=args.retrieval_repeats, generation_samples=args.samples,
               ddim_steps=args.ddim_steps, smoke=args.smoke, posthoc_exploratory=True,
               note="Train/test refer to model task exposure; this is not a headline-suite rerun")
    cp = out / "config.json"
    if cp.exists() and json.loads(cp.read_text(encoding="utf-8")) != cfg:
        raise ValueError("Output config mismatch")
    if not cp.exists(): write_json(cp, cfg)
    model, enc, tr, _, step, ema = load_checkpoint(str(CHECKPOINT), DEVICE)
    if step != 50000 or not ema: raise ValueError("Expected frozen EMA 50k checkpoint")
    split = load_domainshift(str(SPLIT)); raw = load_cifar100()
    loader = DomainShiftLoader(raw, split, "train", device=DEVICE)
    groups = {which: pools_for(split, which, 2 if args.smoke else None) for which in ("train", "test")}
    phases = ("retrieval", "timestep", "generation") if args.phase == "all" else (args.phase,)
    instrument = None
    if "generation" in phases:
        combined = dict(groups["train"]); combined.update(groups["test"])
        instrument = DinoInstrument(loader, combined)
    for which, pools in groups.items():
        for relation in cfg["relations"]:
            if "retrieval" in phases:
                path = out / f"retrieval_{which}_{relation}.json"
                if not path.exists(): write_json(path, retrieval(enc, tr, loader, pools, relation,
                                          2 if args.smoke else args.retrieval_repeats))
            if "timestep" in phases:
                path = out / f"timestep_{which}_{relation}.json"
                if not path.exists(): write_json(path, timestep_probe(model, enc, loader, pools, relation, which))
            if "generation" in phases:
                path = out / f"direct_target_{which}_{relation}.json"
                if not path.exists(): write_json(path, generation(model, enc, loader, instrument, split, pools,
                                                  which, relation, out, args.samples, args.ddim_steps))
    print(f"Completed CIFAR Priority-7 phase {args.phase}: {out}", flush=True)


if __name__ == "__main__":
    main()

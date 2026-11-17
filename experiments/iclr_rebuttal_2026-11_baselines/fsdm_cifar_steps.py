"""ICLR 2027 rebuttal, external baselines: official FSDM on CIFAR-100 at 50 sampling steps.

An added comparison at equal sampling steps (added on 15 Nov). The 250-step test (fsdm_cifar.py --mode test, FSDM_RESULTS.md)
stays the primary result, in the official configuration. The runs below were fixed before any
result and are reported whatever their direction:

  A  route fsdm_s50_ck080000: checkpoint 80,000 (the frozen validation selection), the official
     ancestral sampler (p_sample_loop, clip_denoised) on 50 respaced steps (timestep_respacing "50").
  C  route fsdm_s50_ck050000: checkpoint 50,000, the same sampler. A row at Meta-Diff's 50,000
     updates, NOT a selected model: the selection candidates were 60k-100k.
  B  (deterministic DDIM on 50 steps at 80,000) is NOT run. The repository's
     GaussianDiffusion.ddim_sample_loop has no context argument, and its loop calls ddim_sample
     without one, so the official sample_conditional.py with use_ddim=True cannot pass the
     support-set context (it would raise on the unexpected keyword c), and passing the context
     through model_kwargs collides with the positional c=None. Running B would need a patched
     repository or a re-written sampling loop; the request excludes both. `check` asserts the
     missing argument, so the reason is tested, not assumed.

Everything else as fsdm_cifar.py --mode test, whose functions are imported, not edited: the 180
Table 1B episodes (K_T = 1, 5, 20; 60 each), 96 samples per episode, noise seed 4321 + 100 i for
every route (so A and C share their noise), EMA weights, the same instruments (pixel SW, energy
MMD, DINO requested-class fraction, the 8-epoch CNN retrained in this run, seed 4321), Meta-Diff
transport (DDIM-50, K_T = 0) regenerated once per episode with its archived Table 1B SW gap
asserted < 1e-5, and the class-cluster bootstrap (20 classes, 10,000 resamples, seed 20261020).
Outputs are new files in work/fsdm/ tagged _steps50; the 250-step run's rows, summary and
results file are hashed before and after and asserted unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fsdm_cifar_ro", HERE / "fsdm_cifar.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)                      # imported, never edited

import torch                                     # noqa: E402
from model.set_diffusion.gaussian_diffusion import GaussianDiffusion  # noqa: E402  (official)

RESPACING = "50"
TAG = "_steps50"
ARMS = {"fsdm_s50_ck080000": (80_000, "A", True), "fsdm_s50_ck050000": (50_000, "C", False)}
PROTECTED = (F.WORK / "fsdm_test_rows.jsonl", F.WORK / "fsdm_test_summary.json", HERE / "FSDM_RESULTS.md")
B_NOT_RUN = ("B (deterministic DDIM-50 at 80k) not run: the repository's ddim_sample_loop takes no "
             "context argument, so the support-set context cannot reach the model without a patch")


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_arm(step: int, dev):
    model, sd = F.load_fsdm(F.WORK / f"fsdm_step{step:06d}.pt", dev, RESPACING)
    assert sd["step"] == step, (sd["step"], step)
    tm = list(model.diffusion.timestep_map)
    assert model.diffusion.num_timesteps == 50 and len(set(tm)) == 50 and tm[0] == 0 and tm[-1] == 999, tm
    return model, sd


def check(a) -> None:
    """Static and CPU checks before any GPU launch: the frozen choice, the missing DDIM context
    argument (the reason B is not run), both checkpoints on the 50-step chain, and a 2-sample
    draw per arm from a 1-image support."""
    fz = json.loads((F.WORK / "fsdm_frozen_ckpt.json").read_text(encoding="utf-8"))
    assert fz["chosen_step"] == 80_000, fz["chosen_step"]
    assert "c" not in inspect.signature(GaussianDiffusion.ddim_sample_loop).parameters
    assert "c" not in inspect.signature(GaussianDiffusion.ddim_sample_loop_progressive).parameters
    assert "c" in inspect.signature(GaussianDiffusion.p_sample_loop).parameters
    dev = torch.device(a.device)
    sup = torch.rand((1, 3, 32, 32), device=dev) * 2 - 1
    for route, (step, arm, _) in ARMS.items():
        model, _ = load_arm(step, dev)
        x = F.fsdm_sample(model, sup, 2, 4321, dev)
        assert x.shape == (2, 3, 32, 32) and torch.isfinite(x).all() and x.abs().max() <= 1.0 + 1e-6
        print(f"check {arm} {route}: ok, {model.diffusion.num_timesteps} steps, "
              f"range [{x.min():.3f}, {x.max():.3f}]", flush=True)
    print("check: ok;", B_NOT_RUN)


def test(a) -> None:
    from single_instance import hold_job_lock
    out = Path(a.out_dir)
    (out / "locks").mkdir(parents=True, exist_ok=True)
    hold_job_lock(out / "locks" / f"fsdm_test{TAG}.lock")
    before = {p.name: digest(p) for p in PROTECTED}
    fz = json.loads((F.WORK / "fsdm_frozen_ckpt.json").read_text(encoding="utf-8"))
    assert fz["chosen_step"] == 80_000, fz["chosen_step"]
    dev = torch.device(a.device)
    models = {route: load_arm(step, dev) for route, (step, _, _) in ARMS.items()}
    lc = importlib.util.spec_from_file_location("lora_cifar_ro", HERE / "lora_cifar.py")
    L = importlib.util.module_from_spec(lc)
    lc.loader.exec_module(L)                     # brings B (frozen evaluation module) and EA
    B, EA = L.B, L.EA
    B.DEVICE = dev
    from evaluation.instruments import train_class_instrument
    head, enc, tr, cfg, split, loader = L.setup("test", dev)
    eps = B.episodes(loader, split, "test")
    assert len(eps) == 180
    archived = {r["episode"]: r for r in EA.read_rows(B.OUT / "B1_B3_test.jsonl") if r["route"] == "transport"}
    for i, e in enumerate(eps):
        assert archived[i]["image_ids"] == e["image_ids"], f"episode {i} differs from Table 1B"
    dino = B.Dino(loader, split)
    raw = B.load_cifar100()
    cnn, cnn_meta = train_class_instrument(raw, split, "test", dev, seed=B.SEED, epochs=8)
    cnn.eval()

    @torch.no_grad()
    def cnn_score(x, fid):
        return float((cnn(x.to(dev)).argmax(1) == cnn_meta["fine_to_row"][fid]).float().mean())

    rows_path = out / f"fsdm_test_rows{TAG}.jsonl"
    done = {(r["episode"], r["route"]) for r in EA.read_rows(rows_path)}
    routes = ("transport",) + tuple(ARMS)
    for i, ep in enumerate(eps):
        if a.limit and i >= a.limit:
            break
        seed = B.SEED + 100 * i
        real = ep["batch"].tgt_query
        pending = [r for r in routes if (i, r) not in done]
        if not pending:
            continue
        real_dino = dino.score(real, ep["fid"])["semantic_fraction"]
        real_cnn = cnn_score(real, ep["fid"])
        for route in pending:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if route == "transport":
                st = B.adapt("transport_no_refine", head, enc, tr, ep["batch"], L.AdaptBudget(steps=0),
                             cfg.diffusion.loss_weighting)
                x = B.generate(head, st.z, 96, seed, 50, dev)
                info = dict(target_images_used=0, sampler="DDIM-50", trainable_params_at_test=0)
            else:
                model, sd = models[route]
                step, arm, selected = ARMS[route]
                x = F.fsdm_sample(model, ep["batch"].tgt_support, 96, seed, dev)
                info = dict(target_images_used=int(ep["k"]), sampler="ancestral, 50 respaced steps",
                            trainable_params_at_test=0, fsdm_params=sum(p.numel() for p in model.parameters()),
                            ckpt_step=sd["step"], arm=arm, selected_on_validation=selected)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            mm = B.metrics(x, real)
            row = dict(episode=i, route=route, fid=ep["fid"], cor=ep["cor"], k=ep["k"], seed=seed,
                       sw=mm["sw"], mmd=mm["mmd"], dino=dino.score(x, ep["fid"])["semantic_fraction"],
                       cnn=cnn_score(x, ep["fid"]), real_dino=real_dino, real_cnn=real_cnn,
                       generation_seconds=secs, n_generated=96, n_query=len(real), **info)
            if route == "transport":
                row["archived_sw_gap"] = abs(row["sw"] - archived[i]["sw"])
                assert row["archived_sw_gap"] < 1e-5, (i, row["archived_sw_gap"])
            if i < 9:
                torch.save(((x[:8].clamp(-1, 1) + 1) * 127.5).round().byte().cpu(),
                           out / f"fsdm_test{TAG}_{i:03d}_{route}_examples.pt")
            with rows_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        print(f"test{TAG} {i + 1}/{len(eps)} class={ep['fid']} {ep['cor']} K={ep['k']}", flush=True)
    summarise(rows_path, EA, out)
    after = {p.name: digest(p) for p in PROTECTED}
    assert after == before, "a file of the 250-step run changed"


def summarise(rows_path: Path, EA, out: Path) -> dict:
    """fsdm_cifar.summarise, with one paired comparison per FSDM route against transport."""
    rows = EA.read_rows(rows_path)
    key = {(r["episode"], r["route"]): r for r in rows}
    n_cls = len({r["fid"] for r in rows})
    idx = np.random.default_rng(20261020).integers(0, n_cls, size=(10000, n_cls))
    res = {"means": {}, "paired": {},
           "arms": {route: dict(ckpt_step=s, arm=arm, selected_on_validation=sel,
                                sampler="official ancestral, 50 respaced steps")
                    for route, (s, arm, sel) in ARMS.items()},
           "not_run": B_NOT_RUN,
           "note": "paired effect = fsdm - transport for SW/MMD, transport - fsdm for DINO/CNN; "
                   "positive favours zero-target transport. Class-cluster bootstrap, 10,000 "
                   "resamples, seed 20261020. FSDM uses K_T target images; transport uses none."}
    for slice_k in (1, 5, 20, "pooled"):
        sel = [r for r in rows if slice_k == "pooled" or r["k"] == slice_k]
        for route in sorted({r["route"] for r in sel}):
            for m in ("sw", "mmd", "dino", "cnn", "real_dino", "real_cnn", "generation_seconds"):
                by = {}
                for r in sel:
                    if r["route"] == route:
                        by.setdefault(r["fid"], []).append(r[m])
                res["means"][f"{route}|K={slice_k}|{m}"] = EA.class_boot(by, idx)
        for route in sorted({r["route"] for r in sel} - {"transport"}):
            for m in ("sw", "mmd", "dino", "cnn"):
                by = {}
                for r in sel:
                    if r["route"] == route and (r["episode"], "transport") in key:
                        o = key[(r["episode"], "transport")]
                        by.setdefault(r["fid"], []).append(r[m] - o[m] if m in ("sw", "mmd") else o[m] - r[m])
                if by:
                    res["paired"][f"{route} vs transport|K={slice_k}|{m}"] = EA.class_boot(by, idx)
    (out / f"fsdm_test_summary{TAG}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("check", "test"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=str(F.WORK))
    a = ap.parse_args()
    {"check": check, "test": test}[a.mode](a)


if __name__ == "__main__":
    main()

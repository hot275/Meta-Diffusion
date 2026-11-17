"""Meta-Diff zero-target transport against the number of sampler steps.

Question: does the generated distribution keep improving as the sampler takes more steps? The
route, the checkpoint, the transported coordinate, the 96 samples per episode, the initial-noise
seed (4321 + 100 i) and the instruments are those of metadiff_sampler_steps.py; only the number of
steps changes. The episodes are the 60 final-test episodes with K_T = 1 (20 classes x 3
corruptions), the budget at which Meta-Diff is compared with the official FSDM.

Settings, fixed on 15 Nov 2026 before any result, all reported:
    DDIM (eta 0)       100, 500, 1000 steps     (50 and 250 exist: eval_rows.jsonl and
    ancestral (eta 1)  50, 100, 500, 1000 steps  metadiff_steps_rows.jsonl)
The schedule has 1,000 training steps, so 1000 is the full chain.

Outputs: work/metadiff_step_sweep_rows.jsonl (resumable, one process at a time) and
work/metadiff_step_sweep_summary.json, which joins the 50- and 250-step rows on the same
episodes and gives, for each sampler, the mean at every step count and the paired difference
between consecutive step counts (more steps minus fewer, so negative SW or MMD means that more
steps is better). Class-cluster bootstrap as in evaluate_arms.py.
Run from the repository root:
    .venv/Scripts/python.exe experiments/iclr_rebuttal_2026-11/metadiff_step_sweep.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_arms as EA  # noqa: E402

WORK = HERE / "work"
ROWS = WORK / "metadiff_step_sweep_rows.jsonl"
SUMMARY = WORK / "metadiff_step_sweep_summary.json"
ARCHIVE = WORK / "eval_rows.jsonl"
STEPS250 = WORK / "metadiff_steps_rows.jsonl"
ORDER = [("ddim", 0.0, 100), ("ddim", 0.0, 500), ("ddim", 0.0, 1000),
         ("ancestral", 1.0, 50), ("ancestral", 1.0, 100), ("ancestral", 1.0, 500), ("ancestral", 1.0, 1000)]
METRICS = ("sw", "mmd", "dino")
N_SAMPLES, K_T = 96, 1


def archived_transport() -> dict:
    rows = {r["episode"]: r for r in EA.read_rows(ARCHIVE)
            if r["arm"] == "headline" and r["route"] == "transport"}
    assert len(rows) == 180, len(rows)
    return rows


def run(a) -> None:
    import torch
    b = EA.load_b()
    from diffusion.sampler import ddim_sample, make_eps_fn

    dev = torch.device(a.device)
    b.DEVICE = dev
    _lock = EA.lock_rows(ROWS)
    model, enc, tr, cfg, split, loader = b.setup("test")
    assert b.digest(b.CKPT).startswith("be2b86b158cf"), "headline checkpoint changed"
    assert model.schedule.n_steps == 1000, model.schedule.n_steps
    eps = b.episodes(loader, split, "test")
    archived = archived_transport()
    dino = b.Dino(loader, split)
    budget = b.AdaptBudget(steps=cfg.adapt.steps, lr=cfg.adapt.lr,
                           beta0=cfg.adapt.beta0, noise_batch=cfg.adapt.noise_batch)
    chosen = [i for i, e in enumerate(eps) if e["k"] == K_T]
    assert len(chosen) == 60, len(chosen)

    def coordinate(i: int):
        ep, seed, ar = eps[i], b.SEED + 100 * i, archived[i]
        assert (ar["fid"], ar["cor"], ar["k"], ar["seed"]) == (ep["fid"], ep["cor"], ep["k"], seed), i
        torch.manual_seed(seed + 2)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed + 2)
        gen = torch.Generator(device=dev).manual_seed(seed + 1)
        st = b.adapt("transport_no_refine", model, enc, tr, ep["batch"], budget,
                     cfg.diffusion.loss_weighting, z_s_override=None, generator=gen)
        assert st.steps_taken == 0
        return st.z, seed

    def score(x, ep: dict) -> dict:
        mm = b.metrics(x, ep["batch"].tgt_query)
        out = dict(sw=float(mm["sw"]), mmd=float(mm["mmd"]),
                   dino=float(dino.score(x, ep["fid"])["semantic_fraction"]))
        assert all(math.isfinite(v) for v in out.values()), out
        return out

    for i in chosen[:2]:                              # the pipeline reproduces the archive at 50 steps
        z, seed = coordinate(i)
        got = score(b.generate(model, z, N_SAMPLES, seed, 50, dev), eps[i])
        gap = max(abs(got[m] - archived[i][m]) for m in METRICS)
        assert gap < 1e-5, f"episode {i}: 50-step route differs from the archive by {gap}"
    print("check: 50-step route reproduces the archive on 2 episodes", flush=True)

    done = {(r["episode"], r["sampler"], r["steps"]) for r in EA.read_rows(ROWS)}
    for sampler, eta, steps in ORDER:
        for n, i in enumerate(chosen):
            if a.limit and n >= a.limit:
                break
            if (i, sampler, steps) in done:
                continue
            z, seed = coordinate(i)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = torch.Generator(device=dev).manual_seed(seed)
            x = ddim_sample(model.schedule, make_eps_fn(model, z), (N_SAMPLES, 3, 32, 32), dev,
                            n_steps=steps, eta=eta, generator=gen, clip_x0=1.0)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ep = eps[i]
            row = dict(episode=i, sampler=sampler, eta=eta, steps=steps, fid=ep["fid"], cor=ep["cor"],
                       k=ep["k"], seed=seed, **score(x, ep), generation_seconds=time.perf_counter() - t0,
                       n_generated=N_SAMPLES, n_query=len(ep["batch"].tgt_query))
            with ROWS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        print(f"{sampler} {steps} steps done", flush=True)


def summarise() -> dict:
    arch = {e: r for e, r in archived_transport().items() if r["k"] == K_T}
    assert len(arch) == 60
    table: dict[tuple, dict] = {("ddim", 50): arch}
    for r in EA.read_rows(STEPS250):
        if r["k"] == K_T:
            table.setdefault(("ddim" if r["eta"] == 0.0 else "ancestral", r["steps"]), {})[r["episode"]] = r
    for r in EA.read_rows(ROWS):
        table.setdefault((r["sampler"], r["steps"]), {})[r["episode"]] = r
    idx = np.random.default_rng(20261020).integers(0, 20, size=(10000, 20))

    def by_class(value) -> dict:
        out = {}
        for e, r in arch.items():
            out.setdefault(r["fid"], []).append(value(e))
        return out

    out = {"note": ("Meta-Diff zero-target transport, headline checkpoint, the 60 final-test episodes with "
                    "K_T = 1, 96 samples each. 'paired': more steps minus fewer for sw and mmd, and fewer "
                    "minus more for dino, so for every metric a negative value means that more steps is "
                    "better. Class-cluster bootstrap, 10,000 resamples, seed 20261020, 20 classes."),
           "complete": {}, "means": {}, "paired_consecutive": {}, "paired_vs_first": {}, "generation_seconds": {}}
    for sampler in ("ddim", "ancestral"):
        counts = sorted(s for (smp, s), rows in table.items() if smp == sampler)
        full = []
        for s in counts:
            rows = table[(sampler, s)]
            out["complete"][f"{sampler}|{s}"] = len(rows) == 60
            if len(rows) != 60:
                continue
            for e, r in rows.items():
                assert (r["fid"], r["cor"], r["k"], r["seed"]) == tuple(arch[e][f] for f in ("fid", "cor", "k", "seed")), e
            full.append(s)
            for m in METRICS:
                out["means"][f"{sampler}|{s}|{m}"] = EA.class_boot(by_class(lambda e: rows[e][m]), idx)
            secs = [r["generation_seconds"] for r in rows.values() if "generation_seconds" in r]
            if secs:
                out["generation_seconds"][f"{sampler}|{s}"] = float(np.mean(secs))
        for lo_s, hi_s in zip(full, full[1:]):
            for m in METRICS:
                sign = 1.0 if m in ("sw", "mmd") else -1.0
                a_, b_ = table[(sampler, lo_s)], table[(sampler, hi_s)]
                out["paired_consecutive"][f"{sampler}|{hi_s} vs {lo_s}|{m}"] = EA.class_boot(
                    by_class(lambda e: sign * (b_[e][m] - a_[e][m])), idx)
        for hi_s in full[1:]:
            for m in METRICS:
                sign = 1.0 if m in ("sw", "mmd") else -1.0
                a_, b_ = table[(sampler, full[0])], table[(sampler, hi_s)]
                out["paired_vs_first"][f"{sampler}|{hi_s} vs {full[0]}|{m}"] = EA.class_boot(
                    by_class(lambda e: sign * (b_[e][m] - a_[e][m])), idx)
    SUMMARY.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for key, v in out["means"].items():
        if key.endswith("|sw"):
            print(f"{key:24s} {v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]")
    for key, v in out["paired_consecutive"].items():
        if key.endswith("|sw"):
            print(f"{key:28s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] {'resolved' if v['resolved'] else 'unresolved'}")
    print("written", SUMMARY)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: the first N of the 60 episodes")
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    if not a.summarise_only:
        run(a)
    summarise()


if __name__ == "__main__":
    main()

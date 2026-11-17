"""Meta-Diff zero-target transport at 250 sampler steps, on the 180 Table 1B test episodes.

The official-FSDM test (experiments/iclr_rebuttal_2026-11_baselines/FSDM_RESULTS.md) pairs
FSDM's own sampler (ancestral, 250 respaced steps) with Meta-Diff's deterministic 50-step
DDIM. This script regenerates Meta-Diff's transport route, from the headline checkpoint,
at the step count of the FSDM sampler, so that the two can be compared at equal steps:

    ddim250    deterministic DDIM (eta 0), 250 steps: Meta-Diff's sampler with more steps
    eta1_250   the same update with eta 1, 250 steps: stochastic, that is ancestral sampling
               on the respaced chain with the posterior variance, the sampler type of FSDM

Both settings, the episodes, the seeds and the metrics were fixed on 15 Nov 2026 before any
result, and every row is reported. Nothing else changes: the checkpoint, the transported
coordinate, the 96 samples per episode, the initial-noise seed (4321 + 100 i) and the
instruments are those of evaluate_arms.py. The CNN class-consistency instrument is retrained
in every evaluation run and is therefore not used here.

Check before any new row: on the first --check-episodes episodes the 50-step route is
regenerated and must reproduce the archived row of work/eval_rows.jsonl (headline,
transport) in SW, MMD and DINO identity.

Outputs: work/metadiff_steps_rows.jsonl (resumable, one process at a time) and
work/metadiff_steps_summary.json. Differences in the summary:

    metadiff.<setting> vs metadiff.ddim50    setting minus DDIM-50 for SW and MMD, DDIM-50
                                             minus setting for DINO: positive favours DDIM-50
    official_fsdm vs metadiff.<setting>      FSDM minus Meta-Diff for SW and MMD, Meta-Diff
                                             minus FSDM for DINO: positive favours Meta-Diff

Class-cluster bootstrap as in evaluate_arms.py (10,000 resamples, seed 20261020).
Run from the repository root:
    .venv/Scripts/python.exe experiments/iclr_rebuttal_2026-11/metadiff_sampler_steps.py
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
ROWS = WORK / "metadiff_steps_rows.jsonl"
SUMMARY = WORK / "metadiff_steps_summary.json"
ARCHIVE = WORK / "eval_rows.jsonl"
FSDM_DIR = HERE.parent / "iclr_rebuttal_2026-11_baselines" / "work" / "fsdm"
FSDM_ROWS = FSDM_DIR / "fsdm_test_rows.jsonl"
FSDM_SUMMARY = FSDM_DIR / "fsdm_test_summary.json"
SETTINGS = {"ddim250": dict(steps=250, eta=0.0), "eta1_250": dict(steps=250, eta=1.0)}
METRICS = ("sw", "mmd", "dino")
LOWER_BETTER = ("sw", "mmd")
N_SAMPLES = 96
N_EPISODES = 180


def archived_transport() -> dict:
    rows = {r["episode"]: r for r in EA.read_rows(ARCHIVE)
            if r["arm"] == "headline" and r["route"] == "transport"}
    assert len(rows) == N_EPISODES, len(rows)
    return rows


def run(a) -> None:
    import torch
    b = EA.load_b()
    from diffusion.sampler import ddim_sample, make_eps_fn

    dev = torch.device(a.device)
    b.DEVICE = dev                                   # Dino, setup and metrics read the global
    WORK.mkdir(parents=True, exist_ok=True)
    _lock = EA.lock_rows(ROWS)                       # held until the process exits

    model, enc, tr, cfg, split, loader = b.setup("test")
    assert b.digest(b.CKPT).startswith("be2b86b158cf"), "headline checkpoint changed"
    eps = b.episodes(loader, split, "test")
    assert len(eps) == N_EPISODES, len(eps)
    archived = archived_transport()
    dino = b.Dino(loader, split)
    budget = b.AdaptBudget(steps=cfg.adapt.steps, lr=cfg.adapt.lr,
                           beta0=cfg.adapt.beta0, noise_batch=cfg.adapt.noise_batch)

    def coordinate(i: int, ep: dict):
        """The transported coordinate of episode i, built exactly as evaluate_arms.py does."""
        seed = b.SEED + 100 * i
        ar = archived[i]
        assert (ar["fid"], ar["cor"], ar["k"], ar["seed"]) == (ep["fid"], ep["cor"], ep["k"], seed), i
        torch.manual_seed(seed + 2)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed + 2)
        gen = torch.Generator(device=dev).manual_seed(seed + 1)
        st = b.adapt("transport_no_refine", model, enc, tr, ep["batch"], budget,
                     cfg.diffusion.loss_weighting, z_s_override=None, generator=gen)
        assert st.steps_taken == ar["steps_taken"] == 0, (i, st.steps_taken)
        return st.z, seed

    def score(x, ep: dict) -> dict:
        mm = b.metrics(x, ep["batch"].tgt_query)
        out = dict(sw=float(mm["sw"]), mmd=float(mm["mmd"]),
                   dino=float(dino.score(x, ep["fid"])["semantic_fraction"]))
        assert all(math.isfinite(v) for v in out.values()), out
        return out

    worst = 0.0
    for i in range(min(a.check_episodes, len(eps))):  # the pipeline reproduces the archive
        z, seed = coordinate(i, eps[i])
        got = score(b.generate(model, z, N_SAMPLES, seed, 50, dev), eps[i])
        gap = max(abs(got[m] - archived[i][m]) for m in METRICS)
        assert gap < 1e-5, f"episode {i}: 50-step route differs from the archive by {gap}"
        worst = max(worst, gap)
    print(f"check: 50-step route reproduces the archive on {a.check_episodes} episodes "
          f"(largest gap {worst:.1e})", flush=True)

    done = {(r["episode"], r["setting"]) for r in EA.read_rows(ROWS)}
    for name in a.settings:
        s = SETTINGS[name]
        for i, ep in enumerate(eps):
            if a.limit and i >= a.limit:
                break
            if (i, name) in done:
                continue
            z, seed = coordinate(i, ep)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = torch.Generator(device=dev).manual_seed(seed)
            x = ddim_sample(model.schedule, make_eps_fn(model, z), (N_SAMPLES, 3, 32, 32), dev,
                            n_steps=s["steps"], eta=s["eta"], generator=gen, clip_x0=1.0)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            row = dict(episode=i, setting=name, steps=s["steps"], eta=s["eta"], fid=ep["fid"],
                       cor=ep["cor"], k=ep["k"], seed=seed, **score(x, ep),
                       generation_seconds=secs, n_generated=N_SAMPLES,
                       n_query=len(ep["batch"].tgt_query))
            with ROWS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            if (i + 1) % 10 == 0 or i + 1 == len(eps):
                print(f"{name} {i + 1}/{len(eps)} class={ep['fid']} {ep['cor']} K={ep['k']} "
                      f"{secs:.1f}s", flush=True)
    if dev.type == "cuda":
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB",
              flush=True)


def summarise() -> dict:
    rows = EA.read_rows(ROWS)
    arch = archived_transport()
    fsdm = {r["episode"]: r for r in EA.read_rows(FSDM_ROWS) if r["route"] == "fsdm"}
    assert len(fsdm) == N_EPISODES, len(fsdm)
    for e, r in fsdm.items():
        assert (r["fid"], r["cor"], r["k"], r["seed"]) == tuple(arch[e][f] for f in ("fid", "cor", "k", "seed")), e
    n_cls = len({r["fid"] for r in arch.values()})
    assert n_cls == 20, n_cls
    idx = np.random.default_rng(20261020).integers(0, n_cls, size=(10000, n_cls))

    def slices(src: dict):
        for slice_k in (1, 5, 20, "pooled"):
            eps = [e for e, r in src.items() if slice_k == "pooled" or r["k"] == slice_k]
            assert len(eps) == (N_EPISODES if slice_k == "pooled" else N_EPISODES // 3), (slice_k, len(eps))
            yield slice_k, eps

    def by_class(eps, value) -> dict:
        out = {}
        for e in eps:
            out.setdefault(arch[e]["fid"], []).append(value(e))
        return out

    out = {"note": ("Meta-Diff zero-target transport from the headline checkpoint at other sampler "
                    "settings; 180 Table 1B test episodes, 96 samples each. "
                    "'<setting> vs metadiff.ddim50': setting minus DDIM-50 for sw and mmd, DDIM-50 "
                    "minus setting for dino, so positive favours DDIM-50. "
                    "'official_fsdm vs metadiff.<setting>': FSDM (ancestral, 250 steps, K_T target "
                    "images) minus Meta-Diff for sw and mmd, Meta-Diff minus FSDM for dino, so "
                    "positive favours Meta-Diff. Class-cluster bootstrap, 10,000 resamples, seed "
                    "20261020, 20 classes."),
           "settings": SETTINGS, "complete": {}, "means": {}, "paired": {}, "generation_seconds": {}}

    # The pairing code must reproduce the baselines' own FSDM-against-DDIM-50 numbers.
    theirs = json.loads(FSDM_SUMMARY.read_text(encoding="utf-8"))["paired"]
    for slice_k, eps in slices(arch):
        for m in METRICS:
            sign = 1.0 if m in LOWER_BETTER else -1.0
            v = EA.class_boot(by_class(eps, lambda e: sign * (fsdm[e][m] - arch[e][m])), idx)
            ref = theirs[f"fsdm vs transport|K={slice_k}|{m}"]
            assert abs(v["mean"] - ref["mean"]) < 1e-9 and abs(v["lo"] - ref["lo"]) < 1e-9, (slice_k, m)
            out["paired"][f"official_fsdm vs metadiff.ddim50|K={slice_k}|{m}"] = v
            out["means"][f"metadiff.ddim50|K={slice_k}|{m}"] = EA.class_boot(by_class(eps, lambda e: arch[e][m]), idx)
            out["means"][f"official_fsdm|K={slice_k}|{m}"] = EA.class_boot(by_class(eps, lambda e: fsdm[e][m]), idx)

    for name in SETTINGS:
        mine = {r["episode"]: r for r in rows if r["setting"] == name}
        out["complete"][name] = len(mine) == N_EPISODES
        if len(mine) != N_EPISODES:
            print(f"{name}: {len(mine)} of {N_EPISODES} episodes, not summarised")
            continue
        for e, r in mine.items():
            assert (r["fid"], r["cor"], r["k"], r["seed"]) == tuple(arch[e][f] for f in ("fid", "cor", "k", "seed")), e
            assert r["n_generated"] == N_SAMPLES and r["steps"] == SETTINGS[name]["steps"]
        out["generation_seconds"][name] = float(np.mean([r["generation_seconds"] for r in mine.values()]))
        for slice_k, eps in slices(mine):
            for m in METRICS:
                sign = 1.0 if m in LOWER_BETTER else -1.0
                out["means"][f"metadiff.{name}|K={slice_k}|{m}"] = EA.class_boot(
                    by_class(eps, lambda e: mine[e][m]), idx)
                out["paired"][f"metadiff.{name} vs metadiff.ddim50|K={slice_k}|{m}"] = EA.class_boot(
                    by_class(eps, lambda e: sign * (mine[e][m] - arch[e][m])), idx)
                out["paired"][f"official_fsdm vs metadiff.{name}|K={slice_k}|{m}"] = EA.class_boot(
                    by_class(eps, lambda e: sign * (fsdm[e][m] - mine[e][m])), idx)

    SUMMARY.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for key, v in out["paired"].items():
        if key.endswith("|sw"):
            print(f"{key:52s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"
                  f" {'resolved' if v['resolved'] else 'unresolved'}")
    print("written", SUMMARY)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: the first N episodes only")
    ap.add_argument("--check-episodes", type=int, default=3)
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    if not a.summarise_only:
        run(a)
    summarise()


if __name__ == "__main__":
    main()

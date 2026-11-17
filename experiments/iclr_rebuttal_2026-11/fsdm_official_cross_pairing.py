"""Official FSDM against the target-supported routes of this folder's evaluation.

The the baseline experiments's FSDM test (experiments/iclr_rebuttal_2026-11_baselines/work/fsdm/
fsdm_test_rows.jsonl) pairs the official FSDM only with Meta-Diff's zero-target transport
route. This script pairs it, on the same 180 episodes and with the same class-cluster
bootstrap as evaluate_arms.py (10,000 resamples, seed 20261020, percentile 95% interval),
with three routes scored in this folder's eval_rows.jsonl:

    headline.target_only     Meta-Diff's own target-only adaptation at the same K_T
    fsdm.target_set_J0       the internal FSDM-style arm (not the published model)
    fsdm.target_set_J25      the same arm after 25 coordinate steps

Differences are official FSDM minus the other route for SW and MMD, and the other route
minus official FSDM for DINO identity, so a positive value favours the other route.
The CNN class-consistency instrument is retrained in every evaluation run and is therefore
not compared across the two files.

Every check is an assertion. Output: work/fsdm_official_cross_pairing.json.
Run from the repository root:
    .venv/Scripts/python.exe experiments/iclr_rebuttal_2026-11/fsdm_official_cross_pairing.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MINE = HERE / "work" / "eval_rows.jsonl"
FSDM = HERE.parent / "iclr_rebuttal_2026-11_baselines" / "work" / "fsdm" / "fsdm_test_rows.jsonl"
OUT = HERE / "work" / "fsdm_official_cross_pairing.json"
OTHERS = [("headline", "target_only"), ("fsdm", "target_set_J0"), ("fsdm", "target_set_J25")]
LOWER_BETTER = ("sw", "mmd")
HIGHER_BETTER = ("dino",)


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def class_boot(diff_by_class: dict, idx: np.ndarray) -> dict:
    fids = sorted(diff_by_class)
    vals = np.array([np.mean(diff_by_class[f]) for f in fids])
    boots = vals[idx[:, : len(vals)] % len(vals)].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean=float(vals.mean()), lo=float(lo), hi=float(hi),
                resolved=bool(lo > 0 or hi < 0), n_classes=len(vals),
                classes_favouring_fsdm=int((vals < 0).sum()))


def main() -> None:
    mine = read_rows(MINE)
    theirs = read_rows(FSDM)
    off = {r["episode"]: r for r in theirs if r["route"] == "fsdm"}
    their_tr = {r["episode"]: r for r in theirs if r["route"] == "transport"}
    my = {(r["episode"], r["arm"], r["route"]): r for r in mine}
    assert len(off) == 180 and len(their_tr) == 180, (len(off), len(their_tr))

    # Same episodes: identical class, corruption, K_T and seed, and identical transport rows.
    gap = 0.0
    for ep, r in their_tr.items():
        m = my[(ep, "headline", "transport")]
        for f in ("fid", "cor", "k", "seed"):
            assert r[f] == m[f] == off[ep][f], (ep, f)
        for f in ("sw", "mmd", "dino"):
            gap = max(gap, abs(r[f] - m[f]))
    assert gap == 0.0, gap
    for v in off.values():
        for f in ("sw", "mmd", "dino"):
            assert np.isfinite(v[f])

    n_cls = len({r["fid"] for r in off.values()})
    assert n_cls == 20, n_cls
    idx = np.random.default_rng(20261020).integers(0, n_cls, size=(10000, n_cls))

    out = {"note": ("official FSDM minus the other route for sw and mmd; the other route minus "
                    "official FSDM for dino; positive favours the other route. Class-cluster "
                    "bootstrap, 10,000 resamples, seed 20261020, 180 episodes, 20 classes."),
           "transport_rows_max_abs_gap": gap, "means": {}, "paired": {}}
    for slice_k in (1, 5, 20, "pooled"):
        eps = [e for e, r in off.items() if slice_k == "pooled" or r["k"] == slice_k]
        assert len(eps) == (180 if slice_k == "pooled" else 60), (slice_k, len(eps))
        for m in LOWER_BETTER + HIGHER_BETTER:
            by = {}
            for e in eps:
                by.setdefault(off[e]["fid"], []).append(off[e][m])
            out["means"][f"official_fsdm|K={slice_k}|{m}"] = class_boot(by, idx)
        for arm, route in OTHERS:
            for m in LOWER_BETTER + HIGHER_BETTER:
                by, by_mean = {}, {}
                for e in eps:
                    other = my[(e, arm, route)]
                    assert other["k"] == off[e]["k"] and other["fid"] == off[e]["fid"], e
                    d = off[e][m] - other[m] if m in LOWER_BETTER else other[m] - off[e][m]
                    by.setdefault(off[e]["fid"], []).append(d)
                    by_mean.setdefault(off[e]["fid"], []).append(other[m])
                out["paired"][f"official_fsdm vs {arm}.{route}|K={slice_k}|{m}"] = class_boot(by, idx)
                out["means"][f"{arm}.{route}|K={slice_k}|{m}"] = class_boot(by_mean, idx)

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, v in out["paired"].items():
        if name.endswith(("|sw", "|mmd")):
            print(f"{name:62s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"
                  f" {'resolved' if v['resolved'] else 'unresolved'}"
                  f" classes for FSDM {v['classes_favouring_fsdm']}/20")
    print("written", OUT)


if __name__ == "__main__":
    main()

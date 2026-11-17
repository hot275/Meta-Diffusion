"""Aggregate the locked disease-level hierarchical wrong-source diagnostic."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from posthoc_controls import ci95

CORRECT = "correct source + transport"
SAME = "wrong disease, same family"
DIFF = "wrong disease, different family"
POP = "population only"
LOWER = {"sig", "sw", "mmd"}
METRICS = ["cls", "ph", "sig", "sw", "mmd"]


def summary(values):
    mu, half = ci95(list(values))
    return {"mean": mu, "half_width_95": half, "n_tasks": len(values)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="experiments/meta_diffusion_final/runs")
    ap.add_argument("--out", default="experiments/meta_diffusion_final/metrics/p2_hierarchical")
    a = ap.parse_args()
    payloads = []
    for mode in ("zero", "few"):
        with open(os.path.join(a.run_dir, f"p2_hierarchical_{mode}.json"), encoding="utf-8") as f:
            payloads.append(json.load(f))

    out = {"comparisons": {}, "instrument_ceilings": [
        p.get("instrument_ceilings", {}) for p in payloads]}
    for p in payloads:
        for k_text in next(iter(p["per_cell"].values())):
            budget = out["comparisons"].setdefault(k_text, {})
            tasks = p["conditions"]
            for metric in METRICS:
                raw = {}
                for arm in p["per_cell"]:
                    vals = [float(np.mean(p["per_cell"][arm][k_text][t][metric])) for t in tasks]
                    raw[arm] = {**summary(vals), "per_task": dict(zip(tasks, vals))}
                pairs = {}
                for first, second, label in [
                    (CORRECT, SAME, "correct_vs_same_family_wrong"),
                    (SAME, DIFF, "same_family_wrong_vs_different_family_wrong"),
                    (CORRECT, POP, "correct_vs_population_only"),
                    (SAME, POP, "same_family_wrong_vs_population_only"),
                    (DIFF, POP, "different_family_wrong_vs_population_only"),
                ]:
                    a1 = np.asarray([raw[first]["per_task"][t] for t in tasks])
                    a2 = np.asarray([raw[second]["per_task"][t] for t in tasks])
                    effect = a2 - a1 if metric in LOWER else a1 - a2
                    pairs[label] = {**summary(effect),
                                    "orientation": "positive favours first named condition",
                                    "per_task": dict(zip(tasks, map(float, effect)))}
                budget[metric] = {"absolute": raw, "paired": pairs}

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["# P2 hierarchical wrong-source result", ""]
    for k in sorted(out["comparisons"], key=int):
        lines += [f"## K_T={k}", ""]
        for metric in METRICS:
            d = out["comparisons"][k][metric]
            lines += [f"### {metric}", "", "| Condition | Absolute mean +/- 95% CI |",
                      "|---|---:|"]
            for arm, s in d["absolute"].items():
                lines.append(f"| {arm} | {s['mean']:.4f} +/- {s['half_width_95']:.4f} |")
            lines += ["", "| Paired comparison (positive favours first name) | Effect +/- 95% CI |",
                      "|---|---:|"]
            for name, s in d["paired"].items():
                star = "*" if abs(s["mean"]) > s["half_width_95"] else ""
                lines.append(f"| {name} | {s['mean']:+.4f} +/- {s['half_width_95']:.4f}{star} |")
            lines += ["", "A star means the paired task-level 95% interval excludes zero.", ""]
    out_path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_path.with_suffix('.json')} and {out_path.with_suffix('.md')}")


if __name__ == "__main__":
    main()

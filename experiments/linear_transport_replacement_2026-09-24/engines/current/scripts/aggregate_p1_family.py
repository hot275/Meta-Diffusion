"""Aggregate the three locked P1 family folds and apply the pre-registered gate."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from posthoc_controls import ci95  # noqa: E402

CORRECT = "correct source + transport"
WRONG = "wrong-task source + relation"
LOWER = ("sig", "sw", "mmd")
HIGHER = ("ph", "cls")
METRIC_LABEL = {
    "sig": "phototype-statistic distance",
    "sw": "sliced Wasserstein",
    "mmd": "energy MMD",
    "ph": "phenotype target share",
    "cls": "family semantic consistency",
}


def mean_ci(values: list[float]) -> dict:
    mu, half = ci95(values)
    return {"mean": mu, "half_width_95": half, "n_families": len(values),
            "per_family": values}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=os.path.join(
        _ROOT, "experiments", "meta_diffusion_final", "runs"))
    ap.add_argument("--prefix", default="p1_family")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "experiments", "meta_diffusion_final", "metrics", "p1_family_aggregate"))
    args = ap.parse_args()

    payloads = []
    for fold in range(args.folds):
        for mode in ("zero", "few"):
            path = os.path.join(args.run_dir, f"{args.prefix}_fold{fold}_{mode}.json")
            if not os.path.exists(path):
                raise SystemExit(f"missing required run output: {path}")
            with open(path, encoding="utf-8") as f:
                p = json.load(f)
            p["_path"] = os.path.relpath(path, _ROOT).replace("\\", "/")
            p["_fold"] = fold
            payloads.append(p)

    by_budget: dict[int, dict] = {}
    instruments = []
    seen_family: dict[str, list[int]] = {}
    outer_tests_by_fold: dict[int, list[str]] = {}
    for p in payloads:
        ceilings = p.get("instrument_ceilings", {})
        if ceilings:
            instruments.append({"fold": p["_fold"], "mode": "zero" if p["zero_shot"] else "few",
                                **ceilings})
        for family in p["conditions"]:
            if p["zero_shot"]:
                seen_family.setdefault(family, []).append(p["_fold"])
                outer_tests_by_fold.setdefault(p["_fold"], []).append(family)
        for k_text, _ in next(iter(p["per_cell"].values())).items():
            k = int(k_text)
            slot = by_budget.setdefault(k, {"raw": {}, "paired": {}})
            arms = list(p["per_cell"])
            for metric in (*LOWER, *HIGHER):
                for arm in arms:
                    dest = slot["raw"].setdefault(metric, {}).setdefault(arm, {})
                    for family in p["conditions"]:
                        vals = p["per_cell"][arm][k_text][family][metric]
                        if vals:
                            dest.setdefault(family, []).append(float(np.mean(vals)))

    # P1 has one appearance per family. P4 deliberately has two; average repeated outer-test
    # appearances before treating the family as an independent statistical unit.
    for slot in by_budget.values():
        for arm_map in slot["raw"].values():
            for family_map in arm_map.values():
                for family, values in list(family_map.items()):
                    family_map[family] = float(np.mean(values))

    for k, slot in by_budget.items():
        for metric, arm_map in slot["raw"].items():
            if CORRECT not in arm_map:
                continue
            correct = arm_map[CORRECT]
            for comparator, values in arm_map.items():
                if comparator == CORRECT:
                    continue
                common = sorted(set(correct) & set(values))
                if metric in LOWER:
                    effects = [values[f] - correct[f] for f in common]
                    formula = "comparator - correct (positive favours correct)"
                else:
                    effects = [correct[f] - values[f] for f in common]
                    formula = "correct - comparator (positive favours correct)"
                slot["paired"].setdefault(metric, {})[comparator] = {
                    **mean_ci(effects), "families": common, "formula": formula}
        for metric, arm_map in list(slot["raw"].items()):
            slot["raw"][metric] = {
                arm: {**mean_ci([vals[f] for f in sorted(vals)]),
                      "families": sorted(vals)}
                for arm, vals in arm_map.items()
            }

    validity = {"threshold_overall": 0.40, "threshold_each_test_family": 0.25,
                "folds": []}
    for fold in range(args.folds):
        reps = [x for x in instruments if x["fold"] == fold and x["mode"] == "zero"]
        if len(reps) != 1:
            raise AssertionError(f"fold {fold} has {len(reps)} zero-shot instrument records")
        rep = reps[0]
        acc = rep["condition"]
        tests = sorted(set(outer_tests_by_fold.get(fold, [])))
        overall = float(acc.get("held-out", float("nan")))
        per_test = {f: float(acc.get(f[:22], float("nan"))) for f in tests}
        passed = (math.isfinite(overall) and overall >= 0.40 and
                  all(math.isfinite(v) and v >= 0.25 for v in per_test.values()))
        validity["folds"].append({"fold": fold, "overall": overall,
                                  "per_test_family": per_test, "passed": passed})
    validity["passed"] = all(x["passed"] for x in validity["folds"])

    primary = by_budget[0]["paired"]["cls"][WRONG]
    mu, half = primary["mean"], primary["half_width_95"]
    if not validity["passed"]:
        verdict = "inconclusive: semantic evaluator failed the locked validity rule"
    elif mu >= 0.05 and mu - half > 0:
        verdict = "clearly positive"
    elif mu + half < 0:
        verdict = "negative"
    elif mu + half < 0.05:
        verdict = "source-insensitive under the locked 0.05 margin"
    else:
        verdict = "inconclusive"

    result = {
        "protocol": "experiments/meta_diffusion_final/protocol_lock.md",
        "run_files": [p["_path"] for p in payloads],
        "family_to_outer_folds": seen_family,
        "instrument_validity": validity,
        "budgets": {str(k): by_budget[k] for k in sorted(by_budget)},
        "primary_gate": {"budget": 0, "metric": "family semantic consistency",
                         "comparator": WRONG, "minimum_meaningful_effect": 0.05,
                         "effect": primary, "verdict": verdict},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    result_title = (
        "P1 pathology-family result"
        if args.prefix == "p1_family"
        else "P4 stronger-phenotype pathology-family result"
    )
    lines = [
        f"# {result_title}",
        "",
        f"**Locked primary verdict: {verdict}.**",
        "",
        "The primary effect is correct-family minus wrong-family semantic consistency at "
        "K_T=0; positive favours correct-family transport.",
        "",
        f"Primary effect: {mu:+.4f} +/- {half:.4f} (95% CI half-width; "
        f"n={primary['n_families']} outer-test families).",
        "",
        "## Semantic-instrument validity",
        "",
        "| Fold | Overall held-out accuracy | Minimum test-family accuracy | Pass |",
        "|---:|---:|---:|:---:|",
    ]
    for row in validity["folds"]:
        minimum = min(row["per_test_family"].values())
        lines.append(f"| {row['fold']} | {row['overall']:.3f} | {minimum:.3f} | "
                     f"{'yes' if row['passed'] else 'no'} |")

    for k in sorted(by_budget):
        lines += ["", f"## K_T={k}", ""]
        for metric in (*HIGHER, *LOWER):
            if metric not in by_budget[k]["raw"]:
                continue
            lines += [f"### {METRIC_LABEL[metric]}", "",
                      "| Method | Raw mean +/- 95% CI | Correct-vs-method paired effect |",
                      "|---|---:|---:|"]
            raw = by_budget[k]["raw"][metric]
            paired = by_budget[k]["paired"].get(metric, {})
            for arm, val in raw.items():
                raw_text = f"{val['mean']:.4f} +/- {val['half_width_95']:.4f}"
                if arm == CORRECT:
                    effect_text = "--"
                else:
                    e = paired[arm]
                    star = "*" if abs(e["mean"]) > e["half_width_95"] else ""
                    effect_text = f"{e['mean']:+.4f} +/- {e['half_width_95']:.4f}{star}"
                lines.append(f"| {arm} | {raw_text} | {effect_text} |")
            lines.append("")
            lines.append("Positive paired effects favour correct-family transport. "
                         "A star means the paired 95% CI excludes zero.")

    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:18]))
    print(f"\nwrote {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()

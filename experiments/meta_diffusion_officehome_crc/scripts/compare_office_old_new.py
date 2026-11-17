"""Paired historical-vs-corrective comparison on the same Office test classes."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFFICE = ROOT / "officehome"
RUN = OFFICE / "rerun_effective64"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def boot(values: list[float], seed: int = 4321) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (10_000, len(values)))].mean(1)
    low, high = np.quantile(means, [.025, .975])
    return {
        "mean": float(values.mean()), "ci_lo": float(low), "ci_hi": float(high),
        "significant": bool(low > 0 or high < 0),
    }


def grouped_rows(outer: dict, legacy_mmd: bool) -> dict:
    groups = defaultdict(list)
    for row in outer["rows"]:
        arm = "wrong_transport" if row["arm"].startswith("wrong_transport:") else row["arm"]
        key = row["class"], int(row["K_T"]), arm
        groups[key].append({
            "sw": row["sw"],
            "mmd": row["mmd_legacy_first64"] if legacy_mmd else row["mmd"],
            "semantic_fraction": row["semantic_fraction"],
            "clipart_share": row["clipart_share"],
        })
    return {
        key: {metric: float(np.mean([r[metric] for r in rows]))
              for metric in ("sw", "mmd", "semantic_fraction", "clipart_share")}
        for key, rows in groups.items()
    }


def main() -> None:
    old_outer = read(OFFICE / "metrics/outer_test.json")
    new_outer = read(RUN / "metrics/outer_test.json")
    classes = read(OFFICE / "manifests/officehome_manifest.json")["split"]["test"]
    assert old_outer["n_samples"] == new_outer["n_samples"] == 96
    assert old_outer["repeats"] == new_outer["repeats"] == 8
    old = grouped_rows(old_outer, legacy_mmd=False)
    new = grouped_rows(new_outer, legacy_mmd=True)
    assert set(old) == set(new)
    rows = []
    for k, arm in [
        (0, "correct_transport"), (0, "wrong_transport"),
        (0, "relation_only"), (0, "source_reuse"),
        (1, "correct_transport"), (1, "target_only"), (1, "full_ft"),
        (5, "correct_transport"), (5, "target_only"), (5, "full_ft"),
        (10, "correct_transport"), (10, "target_only"), (10, "full_ft"),
    ]:
        cell = {"K_T": k, "arm": arm}
        for metric in ("sw", "mmd", "semantic_fraction", "clipart_share"):
            before = [old[cls, k, arm][metric] for cls in classes]
            after = [new[cls, k, arm][metric] for cls in classes]
            sign = 1 if metric in ("sw", "mmd") else -1
            # Positive change means the corrective run improved this route's metric.
            improvement = [sign * (a - b) for a, b in zip(before, after)]
            cell[metric] = {
                "old_absolute": float(np.mean(before)),
                "new_absolute": float(np.mean(after)),
                "new_improvement_over_old": boot(improvement),
            }
        rows.append(cell)
    advantage_rows = []
    for k, arm in [
        (0, "wrong_transport"), (0, "relation_only"), (0, "source_reuse"),
        (1, "target_only"), (1, "full_ft"),
        (5, "target_only"), (5, "full_ft"),
        (10, "target_only"), (10, "full_ft"),
    ]:
        row = {"K_T": k, "comparator": arm}
        for metric in ("sw", "mmd", "semantic_fraction", "clipart_share"):
            sign = 1 if metric in ("sw", "mmd") else -1
            old_effect = [
                sign * (old[cls, k, arm][metric]
                        - old[cls, k, "correct_transport"][metric])
                for cls in classes
            ]
            new_effect = [
                sign * (new[cls, k, arm][metric]
                        - new[cls, k, "correct_transport"][metric])
                for cls in classes
            ]
            row[metric] = {
                "old_main_advantage": boot(old_effect),
                "new_main_advantage": boot(new_effect),
                "change_in_main_advantage_new_minus_old":
                    boot([n - o for n, o in zip(new_effect, old_effect)]),
            }
        advantage_rows.append(row)
    payload = {
        "note": (
            "MMD compares the old first-64 estimator with the same first-64 "
            "estimator recomputed from new samples. The new report's primary "
            "MMD instead uses all 96 generated images and must not be directly "
            "compared with old MMD values. The corrective run also tunes the "
            "target-only baseline on validation classes, so differences in "
            "target-only outcomes are not attributable solely to training batch."
        ),
        "unit": "10 paired held-out classes; 8 generation repeats averaged within class",
        "metric_direction": "positive new_improvement_over_old and positive change_in_main_advantage favour the corrective run",
        "absolute_route_rows": rows,
        "main_advantage_rows": advantage_rows,
    }
    out = RUN / "metrics/old_new_comparison.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    text = [
        "# Historical versus corrective Office-Home run",
        "",
        "The old run did not meet the effective-batch requirement. This comparison",
        "does not turn it into a protocol-conforming result. Positive changes below",
        "favour the new run; a star means the 10-class paired bootstrap 95% CI",
        "excludes zero. MMD here uses the legacy first-64 estimator on both runs;",
        "the new report's all-96 MMD is a separate, plan-aligned statistic.",
        "Target-only was validation-tuned in the corrective run, so its change",
        "relative to the old run cannot be attributed solely to training batch.",
        "",
        "| K | Route | Old SW | New SW | New SW improvement [95% CI] | Old requested class | New requested class | New semantic improvement [95% CI] |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | --- |",
    ]

    def effect(info: dict, digits: int = 6, scale: int = 1) -> str:
        star = "*" if info["significant"] else ""
        return (f'{info["mean"]*scale:.{digits}f}{star} '
                f'[{info["ci_lo"]*scale:.{digits}f},{info["ci_hi"]*scale:.{digits}f}]')

    for row in rows:
        sw = row["sw"]
        sem = row["semantic_fraction"]
        text.append(
            f'| {row["K_T"]} | {row["arm"]} | {sw["old_absolute"]:.6f} | '
            f'{sw["new_absolute"]:.6f} | {effect(sw["new_improvement_over_old"])} | '
            f'{sem["old_absolute"]*100:.2f}% | {sem["new_absolute"]*100:.2f}% | '
            f'{effect(sem["new_improvement_over_old"],3,100)} pp |'
        )
    text += [
        "",
        "| K | Comparator | Old main SW advantage | New main SW advantage | Change in advantage [95% CI] |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in advantage_rows:
        sw = row["sw"]
        text.append(
            f'| {row["K_T"]} | {row["comparator"]} | '
            f'{sw["old_main_advantage"]["mean"]:.6f} | '
            f'{sw["new_main_advantage"]["mean"]:.6f} | '
            f'{effect(sw["change_in_main_advantage_new_minus_old"])} |'
        )
    (RUN / "old_new_comparison.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

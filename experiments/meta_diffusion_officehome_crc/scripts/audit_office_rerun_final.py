"""Read-only protocol invariant audit of the complete effective-64 rerun."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "officehome/rerun_effective64"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    manifest = read(ROOT / "officehome/manifests/officehome_manifest.json")
    selection = read(RUN / "metrics/checkpoint_selection.json")
    target = read(RUN / "metrics/target_only_tuning.json")
    full = read(RUN / "metrics/full_ft_tuning.json")
    controls = read(RUN / "metrics/validation_zero_controls.json")
    outer = read(RUN / "metrics/outer_test.json")
    efficiency = read(RUN / "metrics/efficiency_adaptation_only.json")
    checkpoint = selection["chosen"]["checkpoint"]
    assert all(item["checkpoint"] == checkpoint
               for item in (target, full, controls, outer, efficiency))
    assert selection["chosen"]["step"] in range(20_000, 50_001, 5_000)
    assert len(selection["rows"]) == 7
    assert len(target["grid"]) == 21
    assert len(full["grid"]) == 9
    assert all(not row["failures"] for row in target["grid"] + full["grid"])
    for budget in (1, 5, 10):
        for tuning in (target, full):
            scores = {(
                row["steps"], row["lr"]): row["per_K"][str(budget)]["mean"]
                for row in tuning["grid"]
            }
            choice = tuning["chosen"][str(budget)]
            pair = (choice["steps"],
                    choice["lr"] if tuning is target else choice["lr_weights"])
            assert scores[pair] == min(scores.values())

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert ckpt["config"]["train"]["grad_accum_steps"] == 2
    assert ckpt["step"] == selection["chosen"]["step"]
    del ckpt
    name = "officehome_film_linear_seed12345_eff64"
    logs = [json.loads(line) for line in
            (RUN / "checkpoints" / f"{name}_log.jsonl").read_text().splitlines()]
    training_rows = [row for row in logs if "grad_accum_steps" in row]
    diagnostic_rows = [row for row in logs if "warnings" in row]
    assert training_rows[-1]["step"] == 50_000
    assert all(
        row["grad_accum_steps"] == 2
        and row["effective_query_observations"] == 64
        and row["distinct_query_images_in_episode"] == 36
        for row in training_rows
    )
    assert all(not row["warnings"] for row in diagnostic_rows)
    assert outer["n_samples"] == 96 and outer["repeats"] == 8
    assert outer["ddim_steps"] == 50 and outer["ema"]
    classes = manifest["split"]["test"]
    assert len(classes) == 10 and len(outer["rows"]) == 1200
    groups = defaultdict(list)
    unique_paths = set()
    for row in outer["rows"]:
        key = row["class"], row["repeat"]
        groups[key].append(row)
        cls, k = row["class"], row["K_T"]
        pool = manifest["pools"][f"test:{cls}"]
        assert row["target_query_ids"] == pool["clipart_query"]
        assert not set(row["target_query_ids"]) & set(pool["clipart_support_order"])
        if row["arm"] in ("target_only", "full_ft"):
            assert row["target_support_ids"] == pool["clipart_support_order"][:k]
            assert row["source_support_ids"] == []
        else:
            assert row["target_support_ids"] == []
        if row["arm"] in ("correct_transport", "source_reuse"):
            assert set(row["source_support_ids"]) <= set(pool["product_support_pool"])
            assert not set(row["source_support_ids"]) & set(pool["product_query"])
        if row["arm"].startswith("wrong_transport:"):
            wrong = row["arm"].split(":", 1)[1]
            assert wrong in manifest["wrong_source_assignments"][cls]
            wrong_pool = manifest["pools"][f"test:{wrong}"]
            assert set(row["source_support_ids"]) <= set(
                wrong_pool["product_support_pool"])
            assert not set(row["source_support_ids"]) & set(
                wrong_pool["product_query"])
        path = ROOT / row["sample_path"]
        assert path.is_file() and RUN in path.parents
        unique_paths.add(path)
    for cls in classes:
        for repeat in range(8):
            group = groups[cls, repeat]
            assert len(group) == 15
            assert len({row["seed"] for row in group}) == 1
            assert len({tuple(row["target_query_ids"]) for row in group}) == 1
            for k in (0, 1, 5, 10):
                arms = [row["arm"] for row in group if row["K_T"] == k]
                if k == 0:
                    expected = Counter(
                        ["correct_transport", "relation_only", "source_reuse"]
                        + [f"wrong_transport:{wrong}"
                           for wrong in manifest["wrong_source_assignments"][cls]])
                    assert Counter(arms) == expected
                else:
                    assert Counter(arms) == Counter(
                        ["correct_transport", "target_only", "full_ft"])
    assert len(groups) == 80 and len(unique_paths) == 960
    assert len(outer["task_level"]) == 130
    assert len(efficiency["rows"]) == 60
    with (RUN / "condition_registry.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        registry = list(csv.DictReader(handle))
    assert len(registry) == 1200
    summary = {
        "status": "PASS",
        "checkpoint_step": selection["chosen"]["step"],
        "training_log_rows": len(training_rows),
        "diagnostic_rows": len(diagnostic_rows),
        "validation_checkpoint_candidates": len(selection["rows"]),
        "target_only_grid_cells": len(target["grid"]),
        "full_ft_grid_cells": len(full["grid"]),
        "outer_test_classes": len(classes),
        "outer_test_raw_rows": len(outer["rows"]),
        "outer_test_class_repeat_groups": len(groups),
        "unique_generated_sample_files": len(unique_paths),
        "task_level_rows": len(outer["task_level"]),
        "condition_registry_rows": len(registry),
        "efficiency_replay_rows": len(efficiency["rows"]),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

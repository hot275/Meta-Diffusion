"""Summarize complete B1/B2/B3 records with paired, class-level uncertainty."""
from pathlib import Path
import json, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "experiments"
SEED, NBOOT = 20261020, 10000
CORS = {"gaussian_blur", "gaussian_noise", "contrast"}


def read(name):
    return [json.loads(s) for s in (OUT / name).read_text(encoding="utf-8").splitlines()]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summary(values, paired=False, three_corruptions=True):
    classes = sorted({key[0] for key in values})
    assert len(classes) == 20
    if three_corruptions:
        assert all({key[1] for key in values if key[0] == c} == CORS for c in classes)
    x = np.array([np.mean([v for key, v in values.items() if key[0] == c]) for c in classes])
    assert np.isfinite(x).all()
    indices = np.random.default_rng(SEED).integers(20, size=(NBOOT, 20))
    lo, hi = np.quantile(x[indices].mean(1), [.025, .975])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)],
                n_classes=20, n_episodes=len(values), paired=paired,
                significant=bool(paired and (lo > 0 or hi < 0)))


def values(rows, route, k, metric):
    rs = [r for r in rows if r["route"] == route and r["k"] == k]
    result = {(r["fid"], r["cor"]): r[metric] for r in rs}
    assert len(result) == len(rs) == 60
    return result


def analyze(rows):
    out = {}
    for route in sorted({r["route"] for r in rows}):
        out[route] = {}
        for k in sorted({r["k"] for r in rows if r["route"] == route}):
            out[route][str(k)] = {}
            for metric in ["sw", "mmd", "semantic_fraction"]:
                v = values(rows, route, k, metric)
                entry = {"absolute": summary(v)}
                if route != "transport":
                    ref = values(rows, "transport", k, metric)
                    assert v.keys() == ref.keys()
                    sign = -1 if metric == "semantic_fraction" else 1
                    entry["main_relative"] = summary(
                        {key: sign * (v[key] - ref[key]) for key in sorted(v)}, True)
                out[route][str(k)][metric] = entry
    return out


def verify(rows, expected):
    assert len(rows) == expected
    assert len({(r["episode"], r["route"]) for r in rows}) == len(rows)
    grouped = {}
    for row in rows:
        assert row["n_generated"] == 96 and row["n_query"] == 128
        ids = row["image_ids"]
        assert len(ids["target_support"]) == row["k"]
        assert len(ids["source_support"]) == 64
        assert set(ids["target_support"]).isdisjoint(ids["target_query"])
        assert row["dropout_seed"] == row["generation_seed"] + 2
        assert len(row["semantic_predictions"]) == 96
        assert len(row["real_semantic_predictions"]) == 128
        assert abs(row["semantic_fraction"] -
                   np.mean(np.array(row["semantic_predictions"]) == row["fid"])) < 1e-7
        assert abs(row["real_semantic_fraction"] -
                   np.mean(np.array(row["real_semantic_predictions"]) == row["fid"])) < 1e-7
        if row["route"] in ("transport", "source_then_corruption"):
            assert row["adaptation_steps"] == 0
        grouped.setdefault(row["episode"], []).append(row)
    assert len(grouped) == 180
    for rs in grouped.values():
        for row in rs[1:]:
            assert row["image_ids"] == rs[0]["image_ids"]
            assert row["generation_seed"] == rs[0]["generation_seed"]
            assert row["real_semantic_predictions"] == rs[0]["real_semantic_predictions"]


def main():
    b13, b2, val = read("B1_B3_test.jsonl"), read("B2_test.jsonl"), read("B2_validation.jsonl")
    verify(b13, 600)
    verify(b2, 540)
    assert len(val) == 144 and len({(r["episode"], r["route"]) for r in val}) == 144
    protocol = json.loads((OUT / "protocol_locked.json").read_text())
    budget = json.loads((OUT / "B2_frozen_budget.json").read_text())
    assert budget["validation_sha256"] == digest(OUT / "B2_validation.jsonl")
    assert budget["protocol_sha256"] == digest(OUT / "protocol_locked.json")
    val_classes = sorted({r["fid"] for r in val})
    test_classes = sorted({r["fid"] for r in b2})
    assert val_classes == sorted(protocol["B2"]["classes"])
    assert set(val_classes).isdisjoint(test_classes)
    for c in test_classes:
        for cor in CORS:
            group = [r for r in b2 if r["fid"] == c and r["cor"] == cor]
            ref = next(r for r in group if r["k"] == 20)
            for row in group:
                assert row["generation_seed"] == ref["generation_seed"]
                for field in ["source_support", "source_query", "target_query"]:
                    assert row["image_ids"][field] == ref["image_ids"][field]
                assert row["image_ids"]["target_support"] == ref["image_ids"]["target_support"][:row["k"]]
                if row["route"] == "full_ft":
                    for field, v in budget["chosen"].items():
                        assert row["budget"][field] == v
                    assert row["adaptation_steps"] == budget["chosen"]["steps"]
                    k = row["k"]
                    assert max(1, row["budget"]["noise_batch"] // k) * k == 20
            zero = [r for r in group if r["route"] == "transport"]
            assert len({r["sw"] for r in zero}) == 1
            assert len({tuple(r["semantic_predictions"]) for r in zero}) == 1

    panels = dict(B1_B3=analyze(b13), B2=analyze(b2))
    calibration = {}
    for name, rows in [("B1_B3", b13), ("B2", b2)]:
        calibration[name] = {str(k): summary(values(rows, "transport", k, "real_semantic_fraction"))
                             for k in [1, 5, 20]}
    # The change in K is paired within the controlled panel.
    k_effects = {}
    for route in ["target_only", "full_ft"]:
        k_effects[route] = {}
        for k in [5, 20]:
            k_effects[route][f"{k}_minus_1"] = {}
            for metric in ["sw", "mmd", "semantic_fraction"]:
                v, ref = values(b2, route, k, metric), values(b2, route, 1, metric)
                k_effects[route][f"{k}_minus_1"][metric] = summary(
                    {key: v[key] - ref[key] for key in sorted(v)}, True)
    b1_by_corruption = {}
    for cor in sorted(CORS):
        b1_by_corruption[cor] = {}
        for metric in ["sw", "mmd", "semantic_fraction"]:
            base = values(b13, "source_then_corruption", 1, metric)
            trans = values(b13, "transport", 1, metric)
            sign = -1 if metric == "semantic_fraction" else 1
            b1_by_corruption[cor][metric] = summary(
                {key: sign * (base[key] - trans[key]) for key in base if key[1] == cor},
                True, False)
    historical_audit = {}
    for route in ["transport", "target_only", "full_ft"]:
        rr = [r for r in b13 if r["route"] == route]
        diffs = np.array([r["regeneration_sw_difference"] for r in rr])
        historical_audit[route] = dict(max_abs_difference=float(np.max(np.abs(diffs))),
                                      mean_abs_difference=float(np.mean(np.abs(diffs))))
        if route != "full_ft":
            assert np.max(np.abs(diffs)) < 1e-5, (route, "unexpected regeneration discrepancy")
    files = ["B1_B3_test.jsonl", "B2_test.jsonl", "B2_validation.jsonl",
             "protocol_locked.json", "B2_frozen_budget.json", "B3_office_matched_semantics.json"]
    result = dict(
        status="complete_records_validated",
        method=dict(unit="class", resamples=NBOOT, seed=SEED,
                    within_class="equal mean over three corruptions", ci="pointwise percentile 95%",
                    training_checkpoints=1, multiplicity_adjusted=False,
                    comparison_direction="comparator minus transport for SW/MMD; transport minus comparator for semantic fraction"),
        counts=dict(B1_B3=len(b13), B2=len(b2), validation=len(val)),
        validation_classes=val_classes, test_classes=test_classes, common_budget=budget,
        panels=panels, calibration=calibration, controlled_K_effects=k_effects,
        B1_by_corruption=b1_by_corruption,
        historical_A9_SW_audit=historical_audit,
        timing={name: {route: {
            str(k): {metric: float(np.mean([r[metric] for r in rows
                                           if r["route"] == route and r["k"] == k]))
                     for metric in ["adaptation_seconds", "total_seconds"]}
            for k in [1, 5, 20]} for route in ["transport", "target_only", "full_ft"]}
                for name, rows in [("B1_B3", b13), ("B2", b2)]},
        provenance={name: dict(sha256=digest(OUT / name)) for name in files})
    (HERE / "additional_experiment_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [f"Common full-FT budget: {budget['chosen']}"]
    for panel, methods in panels.items():
        for route, ks in methods.items():
            for k, metrics in ks.items():
                for metric, entry in metrics.items():
                    s = entry["absolute"]
                    txt = f"{panel} {route} K={k} {metric}: {s['mean']:.6f} [{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}]"
                    if "main_relative" in entry:
                        s = entry["main_relative"]
                        txt += f"; paired={s['mean']:.6f} [{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}] resolved={s['significant']}"
                    lines.append(txt)
    (HERE / "additional_experiment_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

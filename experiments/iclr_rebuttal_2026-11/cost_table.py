"""ICLR 2027 rebuttal, N5: cost table for E1 (plan section 4, E1 output; section 5 protocol).

No GPU. Collects, for every CIFAR route of Table 1B and the new arms:
    trainable parameters during meta-training, counted from the checkpoints themselves
    meta-training updates and wall time, from the training logs
    deployment inputs (source images M_S, target images K_T)
    test-time updates and the number of values they change
    adaptation and generation seconds per episode, from the archived B1/B3 and B2 rows
and the Office-Home adaptation-only timings measured on an otherwise idle GPU.

Caveats written into the output:
  * The rebuttal arms (direct, notgt, fsdm) were trained while an Office-Home job shared the
    GPU, so their wall times are upper bounds and are not comparable with the headline's.
  * Adaptation and generation seconds come from the archived B1/B3 and B2 runs (RTX 5080);
    whether the GPU was shared during those runs is not recorded.

Usage:  python cost_table.py           writes work/cost_table.json and work/cost_table.md
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / "experiments" / "linear_transport_replacement_2026-09-24"
REV = REPO / "experiments" / "additional_cifar_controls" / "experiments"
OFFICE = (REPO / "experiments" / "meta_diffusion_officehome_crc" / "officehome" / "rerun_effective64"
          / "metrics" / "efficiency_adaptation_only.json")
CK = HERE / "work" / "checkpoints"
CHECKPOINTS = {
    "headline": (EXP / "work" / "checkpoints" / "cifar_ds3_step50000.pt",
                 EXP / "work" / "checkpoints" / "cifar_ds3_log.jsonl"),
    "direct": (CK / "rebuttal_direct_step50000.pt", CK / "rebuttal_direct_log.jsonl"),
    "notgt": (CK / "rebuttal_notgt_step50000.pt", CK / "rebuttal_notgt_log.jsonl"),
    "fsdm": (CK / "rebuttal_fsdm_step50000.pt", CK / "rebuttal_fsdm_log.jsonl"),
}
# which modules each objective back-propagates into (train_arm.py OBJECTIVE; verified by
# its gradient-scope check)
TRAINED = {"headline": ("model", "encoder", "transport"), "direct": ("model", "encoder", "transport"),
           "notgt": ("model", "encoder", "transport"), "fsdm": ("model", "encoder")}
SHARED_GPU = {"headline": False, "direct": True, "notgt": True, "fsdm": True}


def n_params(state: dict) -> int:
    return int(sum(v.numel() for v in state.values() if hasattr(v, "numel")
                   and v.dtype.is_floating_point))


def training_costs() -> dict:
    import torch
    out = {}
    for arm, (ckpt, log) in CHECKPOINTS.items():
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        counts = {m: n_params(obj[m]) for m in ("model", "encoder", "transport")}
        rows = [json.loads(s) for s in log.read_text(encoding="utf-8").splitlines() if s.strip()]
        timed = [r for r in rows if "sec" in r]
        assert timed[-1]["step"] == obj["step"] == 50000, (arm, timed[-1]["step"], obj["step"])
        out[arm] = dict(checkpoint=str(ckpt), updates=int(obj["step"]),
                        parameters_by_module=counts,
                        trainable_parameters=int(sum(counts[m] for m in TRAINED[arm])),
                        wall_seconds=float(timed[-1]["sec"]),
                        gpu_shared_during_training=SHARED_GPU[arm])
    return out


def route_costs() -> dict:
    out = {}
    for name in ("B1_B3_test.jsonl", "B2_test.jsonl"):
        rows = [json.loads(s) for s in (REV / name).read_text(encoding="utf-8").splitlines()
                if s.strip()]
        by = defaultdict(list)
        for r in rows:
            by[(r["route"], r["k"])].append(r)
        for (route, k), rs in sorted(by.items()):
            adapt = np.array([r["adaptation_seconds"] for r in rs])
            gen = np.array([r["total_seconds"] - r["adaptation_seconds"] for r in rs])
            steps = sorted({int(r["adaptation_steps"]) for r in rs})
            budgets = sorted({json.dumps(r.get("budget"), sort_keys=True) for r in rs})
            out[f"{name.split('_test')[0]}|{route}|K={k}"] = dict(
                n_episodes=len(rs), adaptation_steps=steps,
                adaptation_seconds_median=float(np.median(adapt)),
                adaptation_seconds_iqr=[float(np.percentile(adapt, 25)), float(np.percentile(adapt, 75))],
                generation_seconds_median=float(np.median(gen)),
                n_generated=sorted({r["n_generated"] for r in rs}),
                budget=[json.loads(b) for b in budgets])
    return out


def office_costs() -> dict:
    d = json.loads(OFFICE.read_text(encoding="utf-8"))
    by = defaultdict(list)
    for r in d["rows"]:
        by[(r["arm"], r["K_T"])].append(r)
    return {"hardware": d["hardware"], "measurement": d["measurement"],
            "rows": {f"{arm}|K={k}": dict(
                n=len(rs), target_steps=sorted({r["target_steps"] for r in rs}),
                trainable_target_parameters=sorted({r["trainable_target_parameters"] for r in rs}),
                adaptation_seconds_median=float(np.median([r["adaptation_seconds"] for r in rs])),
                peak_gib_median=float(np.median([r["adaptation_peak_bytes"] for r in rs]) / 2**30))
                for (arm, k), rs in sorted(by.items())}}


def main() -> None:
    train = training_costs()
    routes = route_costs()
    office = office_costs()
    k = train["headline"]["parameters_by_module"]
    z_dim = 16
    deploy = [  # route, training arm, target images, test-time updates, values changed
        ("Meta-Diff transport (J=0)", "headline", "0", "0", "0"),
        ("Direct conditioning", "direct", "0", "0", "0"),
        ("Meta-Diff, lambda_T = 0", "notgt", "0", "0", "0"),
        ("Non-parametric coordinate transfer (N1)", "headline", "0", "0", "0"),
        ("Known corruption applied to source images", "-", "0", "0", "0"),
        ("FSDM-style, amortised r(D_T)", "fsdm", "K_T", "0", "0"),
        ("FSDM-style + 25 coordinate steps", "fsdm", "K_T", "25", str(z_dim)),
        ("Target-only coordinate fit", "headline", "K_T", "25", str(z_dim)),
        ("Full fine-tuning", "headline", "K_T", "see budget", str(k["model"])),
    ]
    lines = ["# Cost table (N5)", "",
             "## Meta-training", "",
             "| Arm | Trainable parameters | Updates | Wall time (h) | GPU shared |",
             "|---|---|---|---|---|"]
    for arm, t in train.items():
        lines.append(f"| {arm} | {t['trainable_parameters']:,} | {t['updates']:,} | "
                     f"{t['wall_seconds'] / 3600:.2f} | {'yes' if t['gpu_shared_during_training'] else 'no'} |")
    lines += ["", "Wall times measured with a shared GPU are upper bounds and are not comparable "
              "with the headline run.", "",
              "## Deployment", "",
              "| Route | Trained arm | Target images | Test-time updates | Values changed |",
              "|---|---|---|---|---|"]
    lines += [f"| {r} | {a} | {t} | {u} | {v} |" for r, a, t, u, v in deploy]
    lines += ["", "## Measured per-episode seconds (archived B1/B3 and B2 runs, 96 samples, DDIM-50)", "",
              "| Run, route, K_T | Steps | Adaptation s (median) | Generation s (median) | Budget |",
              "|---|---|---|---|---|"]
    for key, r in routes.items():
        lines.append(f"| {key} | {r['adaptation_steps']} | {r['adaptation_seconds_median']:.2f} | "
                     f"{r['generation_seconds_median']:.2f} | {json.dumps(r['budget'])[:80]} |")
    lines += ["", f"## Office-Home adaptation only ({office['hardware']})", "",
              "| Arm, K_T | Target steps | Values changed | Seconds (median) | Peak GiB |",
              "|---|---|---|---|---|"]
    for key, r in office["rows"].items():
        lines.append(f"| {key} | {r['target_steps']} | {r['trainable_target_parameters']} | "
                     f"{r['adaptation_seconds_median']:.2f} | {r['peak_gib_median']:.2f} |")
    out = {"training": train, "deployment": [dict(zip(("route", "arm", "target_images",
                                                        "test_time_updates", "values_changed"), d))
                                             for d in deploy],
           "cifar_route_seconds": routes, "officehome_adaptation": office,
           "caveats": [
               "direct, notgt and fsdm were trained while another job shared the GPU",
               "B1/B3 and B2 timings do not record whether the GPU was shared",
               "LoRA and source-initialised LoRA costs come from the baseline experiments (pending)"]}
    (HERE / "work" / "cost_table.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (HERE / "work" / "cost_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

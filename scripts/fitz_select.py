"""Select Fitzpatrick17k checkpoints using validation diseases only.

Example::

    python scripts/fitz_select.py fitz_full_basis_m32_k16 fitz_full_film_m32_k16 \
        --out handoff/results/C_fitz_full_model_selection

The selection criterion is fixed before test evaluation: minimum validation
``loss_correct`` among diagnostic steps for which a checkpoint exists. Structural values are
reported as validity diagnostics but never used to choose the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lines = [
        "Fitzpatrick17k model selection on validation diseases",
        "rule: minimum validation loss_correct among saved checkpoint steps; structural "
        "diagnostics are reported but not selected on",
        "",
        f"  {'run':<32}{'trained':>9}{'best val':>11}{'step':>8}{'delta_task':>13}"
        f"{'gain_shuf':>12}{'r_basis':>10}{'warnings':>10}",
    ]
    chosen: dict[str, dict] = {}
    for run in a.runs:
        log_path = os.path.join(_ROOT, "checkpoints", f"{run}_log.jsonl")
        if not os.path.exists(log_path):
            raise SystemExit(f"missing log: {log_path}")
        with open(log_path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        trained = max(row["step"] for row in rows if "L_meta" in row)
        candidates = [
            row for row in rows
            if "diagnostics" in row and os.path.exists(
                os.path.join(_ROOT, "checkpoints", f"{run}_step{row['step']}.pt"))
        ]
        if not candidates:
            raise SystemExit(f"{run}: no diagnostic step has a saved checkpoint")
        best = min(candidates, key=lambda row: row["diagnostics"]["loss_correct"])
        val = best["diagnostics"]
        ckpt = os.path.join(_ROOT, "checkpoints", f"{run}_step{best['step']}.pt")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        score_model = state["config"]["model"].get("score_model", "basis")
        chosen[score_model] = {
            "run": run,
            "step": best["step"],
            "validation_loss_correct": val["loss_correct"],
            "checkpoint": os.path.relpath(ckpt, _ROOT).replace("\\", "/"),
            "score_model": score_model,
            "split": state["config"]["episodes"].get("fitz_path", ""),
            "diagnostics": val,
            "warnings": best.get("warnings", []),
        }
        lines.append(
            f"  {run:<32}{trained:>9}{val['loss_correct']:>11.5f}{best['step']:>8}"
            f"{val['delta_task']:>+13.5f}{val['gain_vs_shuffled']:>+12.5f}"
            f"{val['r_basis']:>10.3f}{len(best.get('warnings', [])):>10}"
        )

    lines += ["", "chosen checkpoints:"]
    for score_model, item in chosen.items():
        lines.append(
            f"  {score_model:<8} {item['checkpoint']} "
            f"(validation loss {item['validation_loss_correct']:.5f})"
        )

    out = a.out if os.path.isabs(a.out) else os.path.join(_ROOT, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

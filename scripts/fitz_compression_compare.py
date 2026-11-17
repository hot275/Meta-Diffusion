"""Summarise the matched Fitzpatrick coordinate-compression evaluations."""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = {"sig": "phototype-statistic distance", "sw": "sliced Wasserstein",
           "mmd": "energy MMD"}
ARMS = ("correct source + transport", "FiLM + transport")


def ci95(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    mu = float(np.mean(xs))
    return mu, 1.96 * float(np.std(xs, ddof=1)) / math.sqrt(len(xs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--result", action="append", required=True, metavar="K=JSON")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    payloads: dict[int, dict] = {}
    for spec in a.result:
        k_text, path = spec.split("=", 1)
        full = path if os.path.isabs(path) else os.path.join(_ROOT, path)
        with open(full, encoding="utf-8") as f:
            payloads[int(k_text)] = json.load(f)
    dims = sorted(payloads)
    ref = payloads[max(dims)]
    for k, p in payloads.items():
        for field in ("conditions", "k_shots", "repeats", "n_samples", "ddim_steps", "seed",
                      "split_checksum"):
            if p.get(field) != ref.get(field):
                raise SystemExit(f"k={k} disagrees with k={max(dims)} on {field}")
        names = {arm["name"] for arm in p["arms"]}
        if not set(ARMS).issubset(names):
            raise SystemExit(f"k={k} is missing a required representation arm")

    lines: list[str] = []

    def emit(line: str = "") -> None:
        print(line)
        lines.append(line)

    emit("Fitzpatrick17k coordinate-compression comparison")
    emit("=" * 56)
    emit(f"dimensions {dims}; {len(ref['conditions'])} held-out diseases; "
         f"K_T={ref['k_shots']}; repeats={ref['repeats']}; "
         f"{ref['n_samples']} samples/cell; DDIM-{ref['ddim_steps']}")
    emit("Intervals use one repeat-averaged value per disease; lower is better.")

    def disease_means(p: dict, arm: str, shot: int, metric: str) -> list[float]:
        return [float(np.mean(p["per_cell"][arm][str(shot)][c][metric]))
                for c in p["conditions"]]

    for metric, title in METRICS.items():
        emit(f"\n{title}")
        header = f"  {'arm / coordinate':<32}" + "".join(
            f"{'K_T=' + str(s):>18}" for s in ref["k_shots"])
        emit(header)
        emit("  " + "-" * (len(header) - 3))
        for arm in ARMS:
            for k in dims:
                row = f"  {(arm + ', k=' + str(k)):<32}"
                for shot in ref["k_shots"]:
                    mu, h = ci95(disease_means(payloads[k], arm, shot, metric))
                    row += f"{mu:>10.4f} +-{h:<6.4f}"
                emit(row)

        emit("  paired compression difference: low-k minus k=16; "
             "positive means k=16 is better")
        for arm in ARMS:
            for k in dims:
                if k == max(dims):
                    continue
                row = f"  {(arm + ', k=' + str(k) + ' vs 16'):<32}"
                for shot in ref["k_shots"]:
                    low = disease_means(payloads[k], arm, shot, metric)
                    high = disease_means(ref, arm, shot, metric)
                    mu, h = ci95([x - y for x, y in zip(low, high)])
                    row += f"{mu:>+10.4f} +-{h:<6.4f}{'*' if abs(mu) > h else ' '}"
                emit(row)

        emit("  paired conditioning difference: FiLM minus basis; "
             "positive means additive basis is better")
        for k in dims:
            row = f"  {'k=' + str(k):<32}"
            for shot in ref["k_shots"]:
                basis = disease_means(payloads[k], ARMS[0], shot, metric)
                film = disease_means(payloads[k], ARMS[1], shot, metric)
                mu, h = ci95([f - b for f, b in zip(film, basis)])
                row += f"{mu:>+10.4f} +-{h:<6.4f}{'*' if abs(mu) > h else ' '}"
            emit(row)
    emit("\n* = disease-level paired 95% interval excludes zero.")

    out = a.out if os.path.isabs(a.out) else os.path.join(_ROOT, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

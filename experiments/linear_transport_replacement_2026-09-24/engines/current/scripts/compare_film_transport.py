"""Compare nonlinear and linear FiLM transport from paired generation JSON files."""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


def ci95(xs) -> tuple[float, float]:
    x = np.asarray(xs, dtype=float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nonlinear_json")
    ap.add_argument("linear_json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    with open(a.nonlinear_json, encoding="utf-8") as f:
        non = json.load(f)
    with open(a.linear_json, encoding="utf-8") as f:
        lin = json.load(f)
    if non["episodes"] != lin["episodes"]:
        raise SystemExit("episode metadata differ; the comparison is not paired")
    ks = [int(k) for k in non["k_shots"]]
    if ks != [int(k) for k in lin["k_shots"]]:
        raise SystemExit("K_T grids differ")
    na = non["per_episode"]["transport"]
    la = lin["per_episode"]["transport"]
    lines = ["FiLM transport structure: nonlinear residual MLP against linear map",
             "=" * 78,
             f"nonlinear {non['checkpoint']}; linear {lin['checkpoint']}",
             f"{len(non['episodes'])} paired validation episodes; positive difference means linear is better"]

    for metric, lower in (("sw", True), ("sig", True), ("mmd", True),
                          ("cls", False), ("sup", False)):
        if metric not in na[str(ks[0])] or not na[str(ks[0])][metric]:
            continue
        lines += ["", metric, f"  {'':<20}" + "".join(f"{'K_T=' + str(k):>21}" for k in ks)]
        row_n, row_l, row_d = "  nonlinear          ", "  linear             ", "  paired difference  "
        for k in ks:
            nv = np.asarray(na[str(k)][metric], dtype=float)
            lv = np.asarray(la[str(k)][metric], dtype=float)
            if len(nv) != len(lv):
                raise SystemExit(f"length mismatch for {metric}, K_T={k}")
            nm, nh = ci95(nv); lm, lh = ci95(lv)
            diff = nv - lv if lower else lv - nv
            dm, dh = ci95(diff)
            row_n += f"{nm:>11.4f} +-{nh:<6.4f}"
            row_l += f"{lm:>11.4f} +-{lh:<6.4f}"
            row_d += f"{dm:>+11.4f} +-{dh:<5.4f}{'*' if abs(dm) > dh else ' '}"
        lines += [row_n, row_l, row_d]
    lines += ["", "* = the 95% paired episode-level interval excludes zero"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()

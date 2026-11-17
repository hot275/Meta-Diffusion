"""Compare full-task and 50%-task CIFAR representation-strength runs."""

from __future__ import annotations

import argparse
import json
import math
import os


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = {
    "sw": "sliced Wasserstein (lower is better)",
    "sig": "transformation-statistic distance (lower is better)",
    "mmd": "energy MMD (lower is better)",
    "cls": "fine-class consistency (higher is better)",
    "sup": "superclass consistency (higher is better)",
}
HIGHER = {"cls", "sup"}


def ci95(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    return mu, 1.96 * math.sqrt(var / n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-basis", required=True)
    ap.add_argument("--full-film", required=True)
    ap.add_argument("--half-basis", required=True)
    ap.add_argument("--half-film", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset-label", default="50%",
                    help="label for the reduced meta-training-task arm")
    ap.add_argument("--subset-count", type=int, default=30,
                    help="number of retained training fine classes")
    a = ap.parse_args()

    def load(path: str) -> dict:
        full = path if os.path.isabs(path) else os.path.join(_ROOT, path)
        with open(full, encoding="utf-8") as f:
            return json.load(f)

    runs = {
        "100% basis": load(a.full_basis),
        "100% FiLM": load(a.full_film),
        f"{a.subset_label} basis": load(a.half_basis),
        f"{a.subset_label} FiLM": load(a.half_film),
    }
    ref = runs["100% basis"]
    for name, p in runs.items():
        if p["episodes"] != ref["episodes"]:
            raise SystemExit(f"{name}: episode list is not paired with the reference")
        for field in ("k_shots", "n_samples", "ddim_steps", "split", "m_source", "k"):
            if p.get(field) != ref.get(field):
                raise SystemExit(f"{name}: protocol mismatch in {field}")

    lines: list[str] = []

    def emit(line: str = "") -> None:
        print(line)
        lines.append(line)

    emit(f"CIFAR-100 meta-training task scarcity: 100% versus {a.subset_label}")
    emit("=" * 66)
    emit(f"{len(ref['episodes'])} paired held-out episodes on split {ref['split']}; "
         f"K_T={ref['k_shots']}; M_S={ref['m_source']}; k={ref['k']}; "
         f"{ref['n_samples']} samples/cell; DDIM-{ref['ddim_steps']}")
    emit(f"The {a.subset_label} split retains {a.subset_count}/60 training fine classes "
         "while preserving all held-out tasks.")

    strategy = "transport"
    for metric, title in METRICS.items():
        if not ref["per_episode"][strategy][str(ref["k_shots"][0])].get(metric):
            continue
        emit(f"\n{title}; correct-source transport without target-time refinement")
        header = f"  {'training / conditioning':<25}" + "".join(
            f"{'K_T=' + str(k):>20}" for k in ref["k_shots"])
        emit(header)
        emit("  " + "-" * (len(header) - 3))
        for name, p in runs.items():
            row = f"  {name:<25}"
            for k in ref["k_shots"]:
                mu, h = ci95(p["per_episode"][strategy][str(k)][metric])
                row += f"{mu:>12.4f} +-{h:<6.4f}"
            emit(row)

        # Sign every scarcity contrast so positive means 50% is worse.
        scarcity_sign = -1 if metric in HIGHER else 1
        emit(f"  paired scarcity difference, positive = {a.subset_label} is worse")
        for arm in ("basis", "FiLM"):
            full, half = runs[f"100% {arm}"], runs[f"{a.subset_label} {arm}"]
            row = f"  {(arm + ': ' + a.subset_label + ' minus 100%'):<25}"
            for k in ref["k_shots"]:
                fv = full["per_episode"][strategy][str(k)][metric]
                hv = half["per_episode"][strategy][str(k)][metric]
                mu, h = ci95([scarcity_sign * (x - y) for x, y in zip(hv, fv)])
                row += f"{mu:>+12.4f} +-{h:<6.4f}{'*' if abs(mu) > h else ' '}"
            emit(row)

        # Same sign convention as A2: positive means the additive basis is better.
        conditioning_sign = -1 if metric in HIGHER else 1
        row = f"  {(a.subset_label + ': FiLM minus basis'):<25}"
        for k in ref["k_shots"]:
            bv = runs[f"{a.subset_label} basis"]["per_episode"][strategy][str(k)][metric]
            fv = runs[f"{a.subset_label} FiLM"]["per_episode"][strategy][str(k)][metric]
            mu, h = ci95([conditioning_sign * (f - b) for f, b in zip(fv, bv)])
            row += f"{mu:>+12.4f} +-{h:<6.4f}{'*' if abs(mu) > h else ' '}"
        emit(row)

    emit("\n* = paired 95% interval over held-out class-relation episodes excludes zero.")
    emit("One training seed per arm; marginal effects remain subject to training-seed uncertainty.")

    out = a.out if os.path.isabs(a.out) else os.path.join(_ROOT, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

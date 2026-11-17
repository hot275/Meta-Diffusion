"""Can a direct image distance tell real age groups apart? Calibrated on training tasks only.

    python scripts/cxr_age_separation.py --out handoff/results/C_cxr_age_separation.txt

The age shift is judged by comparing generated films directly with real films of each age
group -- not through a trained age predictor, whose own biases (it reads young films older and
old films younger, and AP films more centrally still) would be measured along with the
generator. Before a direct distance can say a generated set did NOT move to the target group, it
has to be shown able to see that real groups differ. This measures that, on real films of the
four TRAINING tasks only, so no validation or test image informs the choice of representation.

For each task and each pair of age bins, two sets of N films are drawn -- from different
patients -- and their distance computed; within-bin pairs are two disjoint halves of one bin.
Repeated with fresh draws. A representation can see age when between-bin distances exceed the
within-bin floor, and sees it the right way round when the excess grows with the age gap (0-30
against 60-75 further apart than adjacent bins).

Representations, all computed from the pixels with nothing learned:
  pix32   the 32x32 film, sliced Wasserstein            -- the plan's main small-sample metric
  pix8    4x4 average-pooled to 8x8, sliced Wasserstein -- global anatomy and intensity layout
  hist    the pooled pixel-intensity distribution, 1-D Wasserstein
  mean8   distance between the two sets' mean 8x8 images
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from domains.chestxray import ZipIndex, load_annotations, load_chestxray   # noqa: E402
from evaluation.metrics_analytic import sliced_wasserstein                 # noqa: E402

REPS = ("pix32", "pix8", "hist", "mean8")


def represent(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """x: (N, 3, 32, 32) in [-1, 1], greyscale replicated. One channel carries everything."""
    g = x[:, :1]
    return {"pix32": g.flatten(1), "pix8": F.avg_pool2d(g, 4).flatten(1), "img": g}


def distance(rep: str, a: torch.Tensor, b: torch.Tensor, proj_seed: int = 0) -> float:
    ra, rb = represent(a), represent(b)
    if rep in ("pix32", "pix8"):
        gen = torch.Generator(device=a.device).manual_seed(proj_seed)
        return sliced_wasserstein(ra[rep], rb[rep], n_proj=256, generator=gen)
    if rep == "hist":
        pa = ra["img"].flatten().sort().values
        pb = rb["img"].flatten().sort().values
        n = min(pa.numel(), pb.numel())
        qa = pa[torch.linspace(0, pa.numel() - 1, n, device=a.device).long()]
        qb = pb[torch.linspace(0, pb.numel() - 1, n, device=b.device).long()]
        return float((qa - qb).abs().mean())
    if rep == "mean8":
        return float((ra["pix8"].mean(0) - rb["pix8"].mean(0)).norm())
    raise ValueError(rep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-path", default="artifacts/chestxray_split_v2.json")
    ap.add_argument("--n", type=int, default=96, help="films per set -- the generated set size")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--view", choices=("all", "PA", "AP"), default="all",
                    help="restrict to one view. The 0-30 bin carries the most AP films, and AP "
                         "and PA films differ far more than age groups do, so a separation seen "
                         "on all films may be the view mix rather than age.")
    ap.add_argument("--out", default="handoff/results/C_cxr_age_separation.txt")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(_ROOT, a.split_path), encoding="utf-8") as f:
        split = json.load(f)
    ann = load_annotations()
    bins = [split["source"]["name"]] + [r["name"] for r in split["relations"]]
    bins = sorted(bins, key=lambda b: int(b.split("-")[0]))
    mid = {b: (int(b.split("-")[0]) + int(b.split("-")[1])) / 2 for b in bins}

    # real films per (training task, bin), grouped by patient
    pools: dict[tuple[str, str], dict[str, list[str]]] = {}
    for task in split["split"]["train"]:
        t = split["tasks"][task]
        per_bin = {split["source"]["name"]: t["src_support"] + t["src_query"]}
        for rel, tt in t["targets"].items():
            per_bin[rel] = tt["tgt_support_reserve"] + tt["tgt_query"]
        for b, names in per_bin.items():
            byp: dict[str, list[str]] = {}
            for n in names:
                if a.view != "all" and ann[n].view != a.view:
                    continue
                byp.setdefault(ann[n].patient, []).append(n)
            pools[(task, b)] = byp
    need = sorted({n for byp in pools.values() for v in byp.values() for n in v})
    raw = load_chestxray(names=need, index=ZipIndex(), verbose=True)
    imgs = torch.from_numpy(raw.images).to(dev).permute(0, 3, 1, 2).float().div(127.5).sub(1)

    def fetch(names):
        return imgs[torch.tensor(raw.indices(names), device=dev)]

    rng = np.random.default_rng(a.seed)

    def draw_two(byp_a, byp_b, same: bool):
        """Two sets of n films. If same, the halves come from disjoint patients of one bin."""
        pa = list(byp_a)
        rng.shuffle(pa)
        if same:
            half = len(pa) // 2
            A = [n for p in pa[:half] for n in byp_a[p]]
            B = [n for p in pa[half:] for n in byp_a[p]]
        else:
            pb = list(byp_b)
            A = [n for p in pa for n in byp_a[p]]
            B = [n for p in pb for n in byp_b[p]]
        m = min(a.n, len(A), len(B))
        A = [A[i] for i in rng.permutation(len(A))[:m]]
        B = [B[i] for i in rng.permutation(len(B))[:m]]
        return fetch(A), fetch(B), m

    d: dict[str, dict[tuple[str, str], list[float]]] = {r: {} for r in REPS}
    sizes = []
    for task in split["split"]["train"]:
        for b1, b2 in itertools.combinations_with_replacement(bins, 2):
            for _ in range(a.repeats):
                A, B, m = draw_two(pools[(task, b1)], pools[(task, b2)], same=(b1 == b2))
                sizes.append(m)
                for r in REPS:
                    d[r].setdefault((b1, b2), []).append(distance(r, A, B, proj_seed=0))

    lines = ["Can a direct image distance tell real age groups apart?", "=" * 78,
             f"real films of the {len(split['split']['train'])} TRAINING tasks only "
             f"({', '.join(split['split']['train'])}); view {a.view}; sets of up to {a.n} films, "
             f"{a.repeats} fresh draws per pair; median set size {int(np.median(sizes))}",
             "nothing here is learned; no validation or test film is read", ""]
    verdicts = {}
    for r in REPS:
        within = np.array([np.mean(d[r][(b, b)]) for b in bins])
        floor = float(within.mean())
        lines.append(f"{r}")
        lines.append("  " + f"{'':<8}" + "".join(f"{b:>10}" for b in bins))
        for b1 in bins:
            row = f"  {b1:<8}"
            for b2 in bins:
                key = (b1, b2) if (b1, b2) in d[r] else (b2, b1)
                row += f"{np.mean(d[r][key]):>10.4f}"
            lines.append(row)
        gaps, excess = [], []
        for b1, b2 in itertools.combinations(bins, 2):
            gaps.append(abs(mid[b1] - mid[b2]))
            excess.append(np.mean(d[r][(b1, b2)]) - 0.5 * (np.mean(d[r][(b1, b1)])
                                                          + np.mean(d[r][(b2, b2)])))
        gaps, excess = np.array(gaps), np.array(excess)
        # does the excess over the floor grow with the age gap? rank correlation, 6 pairs
        rk = lambda v: np.argsort(np.argsort(v))
        rho = float(np.corrcoef(rk(gaps), rk(excess))[0, 1])
        sep = float(excess.mean() / floor)
        # noise on the excess: spread of the within-bin distances across draws
        sd_within = float(np.mean([np.std(d[r][(b, b)]) for b in bins]))
        widest = float(excess[np.argmax(gaps)])
        lines.append(f"  within-bin floor {floor:.4f} (draw-to-draw sd {sd_within:.4f}); "
                     f"between-bin excess {excess.mean():+.4f} = {100*sep:+.1f}% of the floor")
        lines.append(f"  excess for the widest gap ({bins[0]} vs {bins[-1]}): {widest:+.4f}; "
                     f"rank correlation of excess with age gap: {rho:+.2f}")
        verdicts[r] = (sep, rho, widest / max(sd_within, 1e-12))
        lines.append("")

    lines.append("verdict -- a representation is usable for the age test only if it separates real")
    lines.append("groups (widest-gap excess well above the draw-to-draw noise) in the right order")
    for r in REPS:
        sep, rho, snr = verdicts[r]
        ok = snr > 2 and rho > 0.5
        lines.append(f"  {r:<6} widest-gap excess = {snr:.1f} x noise, order rho {rho:+.2f} -> "
                     + ("USABLE" if ok else "cannot see age reliably at this sample size"))
    out = os.path.join(_ROOT, a.out)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

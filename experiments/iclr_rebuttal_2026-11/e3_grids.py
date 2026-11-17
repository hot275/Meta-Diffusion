"""ICLR 2027 rebuttal, E3 output "matched image grids" (plan section 4, E3; Fig. 3 in section 5).

Same-noise, labelled grids for DomainNet test classes, from saved samples only (CPU):
real Real-domain sources, real target queries, then every route of the E3 matrix at the same
episode and noise seed (repeat 0): Meta-Diff transport, direct conditioning, kernel transfer,
wrong source, relation only, source reuse, target-only at K_T = 20, and CUT (its translation of
the episode's source images). Per relation, one success (highest transport top-1) and one failure
(largest real-minus-transport top-1), as the plan asks ("successes and failures").

Usage:  python e3_grids.py     writes work/presentation/e3_grid_<relation>.png and e3_grids.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "work" / "presentation"
BENCH = REPO / "experiments" / "iclr_rebuttal_2026-11_benchmarks"
SAMPLES = BENCH / "work" / "domainnet" / "samples" / "e3_test"
CUT = REPO / "experiments" / "iclr_rebuttal_2026-11_baselines" / "work" / "cut" / "domainnet" / "samples_test_iter100000"
SUMMARY = BENCH / "work" / "domainnet" / "eval" / "e3_test_summary.json"
G1 = BENCH / "work" / "domainnet" / "g1" / "test_domainnet_meta_film_linear_seed12345_step50000.json"
N = 6
ROUTES = [("meta", "transport", "Meta-Diff transport"), ("direct", "transport", "Direct conditioning"),
          ("meta", "kernel", "Kernel transfer"), ("meta", "wrong_source", "Wrong source"),
          ("meta", "relation_only", "Relation only"), ("meta", "source_reuse", "Source reuse"),
          ("meta", "target_only_K20", "Target-only, K_T=20")]


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(BENCH))
    import bench_common as bc                      # read-only use of the benchmark's loaders
    cw = json.loads(SUMMARY.read_text(encoding="utf-8"))["classwise"]["meta.transport|K=0"]
    real = {f"{r['class_name']}|{r['target_domain']}": r["real_class_top1"]
            for r in json.loads(G1.read_text(encoding="utf-8"))["rows"] if r["route"] == "direct_target"}
    rel_index = {"clipart": 0, "painting": 1, "sketch": 2}
    table = bc.load_table("domainnet")
    pools = json.loads((BENCH / "work" / "domainnet" / "pools.json").read_text(encoding="utf-8"))["pools"]
    lines = ["# DomainNet E3: matched image grids (test classes, repeat 0)", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    for dom, ri in rel_index.items():
        cells = {k.split("|")[0]: v["class_top1"] for k, v in cw.items() if k.endswith(f"|{dom}")}
        success = max(cells, key=cells.get)
        failure = max(cells, key=lambda c: real.get(f"{c}|{dom}", 0) - cells[c])
        picks = [("success", success), ("failure", failure)]
        nrows = len(picks) * (2 + len(ROUTES) + 1)
        fig, axes = plt.subplots(nrows, N, figsize=(N * 1.05, nrows * 1.08))
        r0 = 0
        for tag, cls in picks:
            stem = f"domainnet__test__{cls}__{dom}__r0"
            zm, zd = np.load(SAMPLES / f"{stem}__meta.npz"), np.load(SAMPLES / f"{stem}__direct.npz")
            zc = np.load(CUT / f"{stem}.npz")
            src = bc.center64(table.images[[table.id_to_row[i] for i in pools[f"test:{cls}"]["source_query"][:N]]])
            tgt = bc.center64(table.images[[table.id_to_row[i] for i in pools[f"test:{cls}:{ri}"]["target_query"][:N]]])
            groups = [("Real source", src), ("Real target", tgt)]
            groups += [(name, (zm if arm == "meta" else zd)[key][:N]) for arm, key, name in ROUTES]
            groups += [("CUT (translations)", zc["translations"][:N])]
            for gi, (label, imgs) in enumerate(groups):
                for j in range(N):
                    ax = axes[r0 + gi, j]
                    ax.imshow(imgs[j])
                    ax.set_xticks([]); ax.set_yticks([])
                    if j == 0:
                        ax.set_ylabel(label, fontsize=5.5, rotation=0, ha="right", va="center")
            axes[r0, 0].set_title(f"{tag}: {cls.replace('_', ' ')} (transport top-1 {cells[cls]:.2f}, "
                                  f"real {real.get(f'{cls}|{dom}', float('nan')):.2f})", fontsize=7, loc="left")
            r0 += len(groups)
            lines.append(f"- Real→{dom}, {tag}: {cls}, transport top-1 {cells[cls]:.3f}, real "
                         f"{real.get(f'{cls}|{dom}', float('nan')):.3f}")
        fig.subplots_adjust(left=0.2, right=0.99, top=0.98, bottom=0.01, hspace=0.25, wspace=0.05)
        png = OUT / f"e3_grid_{dom}.png"
        fig.savefig(png, dpi=150)
        plt.close(fig)
        lines.append(f"  ![Real→{dom}]({png.name})")
    lines += ["", "Generative routes share the episode's noise seed, so columns are matched across them. "
              "CUT shows its translations of the episode's source images. Top-1: CLIP linear probe, 20-way "
              "(chance 0.05). Sources: benchmarks e3_test samples and summary; baselines CUT test samples."]
    (OUT / "e3_grids.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

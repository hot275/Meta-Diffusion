"""ICLR 2027 rebuttal, P4: qualitative failure cases (plan section 5, Semantics).

Labelled image grids of held-out classes where the requested class is not drawn, built from
saved samples only (CPU; nothing is generated):
  DomainNet   G1 samples of the benchmark experiments (direct z_T and full-source transport), beside
              real Real-domain sources and real target queries. Per relation, the two classes
              with the largest gap between real-query top-1 and transport top-1.
  CIFAR-100   the N6 same-noise grids (work/grids/failure_*.png), referenced as they are.
  Office-Home added when office_<rel>_routes_samples.npz exist (run_office.sh).

Usage:  python failure_cases.py     writes work/presentation/failure_cases_*.png and .md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = HERE / "work"
OUT = WORK / "presentation"
BENCH_DIR = REPO / "experiments" / "iclr_rebuttal_2026-11_benchmarks"
G1 = BENCH_DIR / "work" / "domainnet" / "g1" / "test_domainnet_meta_film_linear_seed12345_step50000.json"
G1_SAMPLES = BENCH_DIR / "work" / "domainnet" / "samples" / "g1_test_domainnet_meta_film_linear_seed12345_step50000"
N_SHOW = 6


def pick_domainnet(g1: dict, per_relation: int = 2) -> list[dict]:
    cells = {}
    for r in g1["rows"]:
        cells.setdefault((r["class_name"], r["target_domain"]), {})[r["route"]] = r
    out = []
    for dom in ("clipart", "painting", "sketch"):
        cand = [(c, v) for (c, d), v in cells.items() if d == dom and "transport_full_source" in v]
        cand.sort(key=lambda cv: -(cv[1]["transport_full_source"]["real_class_top1"]
                                   - cv[1]["transport_full_source"]["class_top1"]))
        for c, v in cand[:per_relation]:
            t = v["transport_full_source"]
            out.append({"class": c, "domain": dom, "relation": t["relation"],
                        "real_top1": t["real_class_top1"], "transport_top1": t["class_top1"],
                        "direct_top1": v.get("direct_target", {}).get("class_top1"),
                        "transport_share": t["target_share"], "real_share": t["real_target_share"]})
    return out


def domainnet_figure() -> str | None:
    if not G1.exists():
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(BENCH_DIR))
    import bench_common as bc                       # read-only use of the benchmark's own loaders
    g1 = json.loads(G1.read_text(encoding="utf-8"))
    picks = pick_domainnet(g1)
    table = bc.load_table("domainnet")
    pools = json.loads((BENCH_DIR / "work" / "domainnet" / "pools.json").read_text(encoding="utf-8"))["pools"]
    rows = []
    for p in picks:
        src_ids = pools[f"test:{p['class']}"]["source_query"][:N_SHOW]
        tq = pools[f"test:{p['class']}:{p['relation']}"]["target_query"][:N_SHOW]
        real_src = bc.center64(table.images[[table.id_to_row[i] for i in src_ids]])
        real_tgt = bc.center64(table.images[[table.id_to_row[i] for i in tq]])
        z = np.load(G1_SAMPLES / f"{p['class']}__{p['domain']}.npz")
        rows.append((p, [("Real source", real_src), ("Real target", real_tgt),
                         ("Direct z_T (G1)", z["direct_target"][:N_SHOW]),
                         ("Transport, K_T = 0", z["transport_full_source"][:N_SHOW])]))
    fig, axes = plt.subplots(len(rows) * 4, N_SHOW, figsize=(N_SHOW * 1.1, len(rows) * 4 * 1.12))
    for ri, (p, groups) in enumerate(rows):
        for gi, (label, imgs) in enumerate(groups):
            for j in range(N_SHOW):
                ax = axes[ri * 4 + gi, j]
                ax.imshow(imgs[j])
                ax.set_xticks([]); ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(label, fontsize=6, rotation=0, ha="right", va="center")
            if gi == 0:
                axes[ri * 4, 0].set_title(
                    f"{p['class'].replace('_', ' ')}, Real→{p['domain']}: top-1 real {p['real_top1']:.2f}, "
                    f"transport {p['transport_top1']:.2f}, direct z_T {p['direct_top1']:.2f}",
                    fontsize=7, loc="left")
    fig.tight_layout(h_pad=0.2, w_pad=0.1)
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "failure_cases_domainnet.png"
    fig.savefig(png, dpi=160)
    plt.close(fig)
    lines = ["# DomainNet qualitative failure cases (test classes)", "",
             f"![failure cases]({png.name})", "",
             "Per relation, the two held-out classes with the largest gap between the class probe's "
             "top-1 on real target queries and on transport samples (G1 run, 96 samples per cell; "
             "first six shown). Rows: real Real-domain source images; real target queries; samples "
             "decoded from z_T = r(abundant target support) (G1 diagnostic); correct-source transport "
             "with no target image (K_T = 0). Same instruments as the classwise table.", "",
             "| class | relation | real top-1 | transport top-1 | direct z_T top-1 | transport target share | real target share |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {p['class']} | Real→{p['domain']} | {p['real_top1']:.3f} | {p['transport_top1']:.3f} | "
              f"{p['direct_top1']:.3f} | {p['transport_share']:.3f} | {p['real_share']:.3f} |" for p in picks]
    lines += ["", f"Source: {G1.relative_to(REPO)} and its samples (the benchmark experiments)."]
    (OUT / "failure_cases_domainnet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return png.name


def main() -> None:
    made = [domainnet_figure()]
    grids = sorted((WORK / "grids").glob("failure_*.png"))
    idx = ["# Qualitative failure cases (P4)", "",
           "- DomainNet: [failure_cases_domainnet.md](failure_cases_domainnet.md)" if made[0] else "- DomainNet: pending",
           "- CIFAR-100 (N6 same-noise grids, 8 routes x 8 samples): "
           + ", ".join(f"[{g.name}](../grids/{g.name})" for g in grids),
           "- Office-Home: pending (run_office.sh routes samples)"]
    (OUT / "failure_cases_index.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    print("\n".join(idx))


if __name__ == "__main__":
    main()

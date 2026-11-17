"""ICLR 2027 rebuttal, P4: classwise semantic results (plan section 5, Semantics).

The plan asks to "report classwise results, qualitative failure cases and domain-classifier
accuracy separately". This script builds the classwise tables from finished outputs only;
nothing is regenerated. Per held-out class it gives the requested-class top-1 of generated
images for each route, beside the same instrument on that class's real target queries, and
(Office-Home, DomainNet) the target-domain share. Instruments:
    CIFAR-100     DINO-100 identity (a fixed model, so comparable across evaluation runs; the
                  20-way CNN is retrained per run and is not used here)
    Office-Home   CLIP-65 zero-shot identity; DINOv2 logistic domain classifier
    DomainNet     CLIP linear probe, 20-way; DINOv2 domain classifier (the benchmark experiments)
Datasets whose outputs do not exist yet are skipped and listed at the end of the index.

Usage:  python classwise.py            writes work/presentation/classwise_*.{md,csv}
"""
from __future__ import annotations
import os

import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = HERE / "work"
OUT = WORK / "presentation"
CIFAR_META = Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / "cifar-100-python" / "meta"
BENCH = REPO / "experiments" / "iclr_rebuttal_2026-11_benchmarks" / "work"


def write(name: str, title: str, header: list[str], rows: list[list], notes: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    md = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    md += [""] + notes
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def mean_row(rows, key) -> list:
    return ["mean"] + [float(np.mean([r[i] for r in rows])) if isinstance(rows[0][i], float) else ""
                       for i in range(1, len(rows[0]))]


def cifar() -> str | None:
    path = WORK / "eval_rows.jsonl"
    if not path.exists():
        return None
    names = pickle.loads(CIFAR_META.read_bytes(), encoding="latin1")["fine_label_names"]
    cols = [("headline", "transport", "Meta-Diff transport"), ("direct", "transport", "direct cond."),
            ("film_meta", "transport", "FiLM Meta-Diff"), ("film_direct", "transport", "FiLM direct"),
            ("headline", "wrong_source", "wrong source"), ("headline", "relation_only", "relation only"),
            ("headline", "target_only", "target-only (K_T 1/5/20 pooled)")]
    by = defaultdict(list)
    real = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        by[(r["fid"], r["arm"], r["route"])].append(r["dino"])
        if (r["arm"], r["route"]) == ("headline", "transport"):
            real[r["fid"]].append(r["real_dino"])
    fids = sorted(real)
    rows = [[names[f], float(np.mean(real[f]))]
            + [float(np.mean(by[(f, a, rt)])) if by[(f, a, rt)] else "" for a, rt, _ in cols]
            for f in fids]
    rows.sort(key=lambda r: -r[2])
    write("classwise_cifar100", "CIFAR-100: classwise DINO-100 identity, 20 held-out classes",
          ["class", "real target queries"] + [c[2] for c in cols], rows + [mean_row(rows, 0)],
          ["Each cell: fraction of generated samples whose DINO-100 nearest class is the requested "
           "class, averaged over the class's 9 Table 1B episodes (3 corruptions x K_T 1/5/20). "
           "Chance 1/100. Sorted by Meta-Diff transport.",
           "Source: work/eval_rows.jsonl (evaluate_arms.py)."])
    return "classwise_cifar100"


OFFICE_ARMS = [("correct_transport", 0, "Meta-Diff transport"), ("relation_only", 0, "relation only"),
               ("wrong_transport", 0, "wrong source"), ("source_reuse", 0, "source reuse"),
               ("target_only", 1, "target-only K_T=1"), ("target_only", 5, "target-only K_T=5"),
               ("full_ft", 5, "full FT K_T=5")]
ROUTE_ARMS = [("direct_transport", "direct cond."), ("ridge_transfer", "ridge transfer"),
              ("nn_transfer", "NN transfer"), ("kernel_transfer", "kernel transfer")]


def office(rel: str) -> str | None:
    path = WORK / f"office_{rel}_test.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    routes = WORK / f"office_{rel}_routes.json"
    extra = json.loads(routes.read_text(encoding="utf-8"))["rows"] if routes.exists() else []
    by = defaultdict(list)
    share = defaultdict(list)
    real = defaultdict(list)
    for r in d["rows"] + extra:
        arm = "wrong_transport" if r["arm"].startswith("wrong_transport:") else r["arm"]
        by[(r["class"], arm, r["K_T"])].append(r["identity"])
        share[(r["class"], arm, r["K_T"])].append(r["target_share"])
        if "real_identity" in r:
            real[r["class"]].append(r["real_identity"])
    cols = [(a, k, n) for a, k, n in OFFICE_ARMS if any(key[1:] == (a, k) for key in by)]
    cols += [(a, 0, n) for a, n in ROUTE_ARMS if any(key[1:] == (a, 0) for key in by)]
    classes = sorted(real)
    rows = []
    for c in classes:
        rows.append([c, float(np.mean(real[c]))]
                    + [float(np.mean(by[(c, a, k)])) if by[(c, a, k)] else "" for a, k, _ in cols]
                    + [float(np.mean(share[(c, "correct_transport", 0)]))])
    rows.sort(key=lambda r: -r[2])
    cal = d.get("calibration", {})
    write(f"classwise_officehome_{rel}",
          f"Office-Home {d['source']}→{d['target']}: classwise CLIP-65 identity, "
          f"{len(classes)} held-out classes",
          ["class", "real target queries"] + [n for *_, n in cols] + ["transport target-domain share"],
          rows + [mean_row(rows, 0)],
          [f"Identity: CLIP ViT-B/32 zero-shot, 65-way (chance 0.015), averaged over the class's "
           f"repeats. Target-domain share: DINOv2 logistic domain classifier; its held-out accuracy "
           f"on real images is {cal.get('domain_classifier_heldout_accuracy', float('nan')):.3f} "
           f"(reported separately, as the plan asks).",
           f"Sources: {path.name}" + (f", {routes.name}" if extra else "") + "."])
    return f"classwise_officehome_{rel}"


def domainnet() -> str | None:
    g1 = BENCH / "domainnet" / "g1" / "test_domainnet_meta_film_linear_seed12345_step50000.json"
    if not g1.exists():
        return None
    d = json.loads(g1.read_text(encoding="utf-8"))
    cells = defaultdict(dict)
    for r in d["rows"]:
        cells[(r["class_name"], r["target_domain"])][r["route"]] = r
    rows = []
    for (c, dom), rr in sorted(cells.items()):
        dt, tp = rr.get("direct_target"), rr.get("transport_full_source")
        ref = dt or tp
        rows.append([c, dom, ref["n_target_support"], float(ref["real_class_top1"]),
                     float(dt["class_top1"]) if dt else "", float(tp["class_top1"]) if tp else "",
                     float(ref["real_target_share"]), float(dt["target_share"]) if dt else "",
                     float(tp["target_share"]) if tp else ""])
    rows.sort(key=lambda r: (r[1], -r[3]))
    write("classwise_domainnet_g1", "DomainNet (test): classwise requested-class top-1, G1 diagnostic",
          ["class", "target domain", "n target images in z_T", "real top-1",
           "generated from direct z_T", "generated from transport", "real target share",
           "direct z_T target share", "transport target share"],
          rows + [["mean", "", ""] + [float(np.mean([r[i] for r in rows if r[i] != ""])) for i in range(3, 9)]],
          ["Top-1: CLIP linear probe, 20-way (chance 0.05), on 50 real target queries per cell. "
           "Domain share: DINOv2 domain classifier, 4-way.",
           f"Real source-query domain accuracy: {d['evaluator'].get('source_query_domain_accuracy')}.",
           f"Source: {g1.relative_to(REPO)} (the benchmark experiments). The E3 route matrix is added when "
           "it finishes."])
    return "classwise_domainnet_g1"


def domainnet_e3() -> str | None:
    e3 = BENCH / "domainnet" / "eval" / "e3_test_summary.json"
    g1 = BENCH / "domainnet" / "g1" / "test_domainnet_meta_film_linear_seed12345_step50000.json"
    if not e3.exists():
        return None
    cw = json.loads(e3.read_text(encoding="utf-8"))["classwise"]
    real = {}
    if g1.exists():
        for r in json.loads(g1.read_text(encoding="utf-8"))["rows"]:
            real[f"{r['class_name']}|{r['target_domain']}"] = r["real_class_top1"]
    cols = [("meta.transport|K=0", "Meta-Diff transport"), ("direct.transport|K=0", "direct cond."),
            ("meta.kernel|K=0", "kernel transfer"), ("meta.wrong_source|K=0", "wrong source"),
            ("meta.relation_only|K=0", "relation only"), ("meta.source_reuse|K=0", "source reuse"),
            ("meta.target_only|K=20", "target-only K_T=20")]
    cells = sorted(cw["meta.transport|K=0"])
    rows = []
    for cell in cells:
        c, dom = cell.split("|")
        rows.append([c, dom, float(real[cell]) if cell in real else ""]
                    + [float(cw[k][cell]["class_top1"]) if cell in cw.get(k, {}) else "" for k, _ in cols]
                    + [float(cw["meta.transport|K=0"][cell]["target_share"])])
    rows.sort(key=lambda r: (r[1], -r[3]))
    write("classwise_domainnet_e3", "DomainNet (test): classwise requested-class top-1, E3 route matrix",
          ["class", "target domain", "real target queries"] + [n for _, n in cols] + ["transport target share"],
          rows + [["mean", "", float(np.mean([r[2] for r in rows if r[2] != ""]))]
                  + [float(np.mean([r[i] for r in rows if r[i] != ""])) for i in range(3, 3 + len(cols) + 1)]],
          ["Top-1: CLIP linear probe, 20-way (chance 0.05), averaged over 4 repeats of 96 samples. "
           "Real-query top-1 from the G1 run (same probe, 50 queries). Target share: DINOv2 domain "
           "classifier, 4-way.",
           f"Source: {e3.relative_to(REPO)} (the benchmark experiments)."])
    return "classwise_domainnet_e3"


def main() -> None:
    made, missing = [], []
    for name, fn in [("CIFAR-100", cifar), ("DomainNet E3", domainnet_e3), ("Office-Home C2P", lambda: office("C2P")),
                     ("Office-Home P2R", lambda: office("P2R")), ("Office-Home P2A", lambda: office("P2A")),
                     ("Office-Home P2C", lambda: office("P2C")), ("DomainNet", domainnet)]:
        out = fn()
        (made if out else missing).append(out or name)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classwise_index.md").write_text(
        "# Classwise tables (P4)\n\n" + "\n".join(f"- [{m}]({m}.md)" for m in made)
        + "\n\nNot yet available: " + (", ".join(missing) or "none") + "\n", encoding="utf-8")
    print("made:", made, "| missing:", missing)


if __name__ == "__main__":
    main()

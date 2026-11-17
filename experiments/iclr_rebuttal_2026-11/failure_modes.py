"""ICLR 2027 rebuttal, E5 failure-mode table (plan section 4, E5 output; section 5, Mechanism).

Per dataset and relation, the diagnostics that say why a route fails, from finished outputs only
(CPU; nothing is generated). Columns:
  G1         requested-class identity of samples decoded from a directly estimated z_T (abundant
             target support), beside real target queries: can the generator draw the class at all?
  identity   correct-source transport (K_T = 0) beside real target queries, same instrument
  source     wrong-source minus correct-source transport, SW (positive: the source set matters)
  headroom   source reuse minus transport, SW (positive: the relation adds something)
  coord      transport's squared coordinate error on held-out classes, in between-class-spread
             units, and the best non-parametric predictor's (N1); retrieval top-1 of transport
  hetero     relation heterogeneity on training classes: |z_T - (A z_S + b_c)| / sqrt(spread)
  crossover  smallest K_T at which a target-supported route beats transport in SW (resolved)
Failure modes are assigned by the fixed rules in RULES, stated in the output. Rows whose outputs
do not exist yet are marked pending. Values taken from the submitted paper or its arXiv
revision name their table.

Usage:  python failure_modes.py     writes work/presentation/failure_modes.{md,json}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = HERE / "work"
OUT = WORK / "presentation"
BENCH = REPO / "experiments" / "iclr_rebuttal_2026-11_benchmarks" / "work"
BASE = REPO / "experiments" / "iclr_rebuttal_2026-11_baselines" / "work"
APPX = "arXiv revision appendix"

RULES = {
    "F1 generator capacity": "G1 identity below 0.2 x real identity: the generator does not draw "
                             "held-out classes even from z_T of abundant target images",
    "F2 no source specificity": "wrong-source minus correct-source SW interval includes 0",
    "F3 no headroom": "source-reuse minus transport SW interval includes 0 or favours source reuse",
    "F4 coordinate error": "transport's held-out coordinate error above 1 between-class spread, "
                           "i.e. no closer to its class than a typical other class",
    "F5 heterogeneous relation": "mean |r| / sqrt(spread) above 1 on training classes",
    "F6 early few-shot overtake": "a target-supported route beats transport in SW at K_T <= 5",
}


def ci(e: dict | None, nd: int = 4) -> str:
    if not e:
        return "—"
    return f"{e['mean']:+.{nd}f} [{e['lo']:+.{nd}f}, {e['hi']:+.{nd}f}]"


def includes0(e: dict | None) -> bool | None:
    return None if not e else (e["lo"] <= 0 <= e["hi"])


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cifar_hetero() -> dict:
    """Training-class residual of the headline transport, per corruption, bench units. Uses N1's
    cached class coordinates (coord_transfer_coords.npz) and the headline checkpoint on CPU."""
    cache = WORK / "cifar_hetero.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    import coord_transfer as ct
    os.environ.setdefault("CIFAR100_ROOT", str(Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / "cifar-100-python"))
    sys.path[:0] = [str(ct.ENGINE), str(ct.ENGINE / "scripts")]
    import torch
    from episodes.domainshift import CORRUPTION_ID
    from posthoc_controls import load_checkpoint
    _, enc, tr, cfg, step, ema = load_checkpoint(str(ct.CKPT), torch.device("cpu"))
    flat = np.load(WORK / "coord_transfer_coords.npz")
    info = json.loads((WORK / "coord_transfer.json").read_text(encoding="utf-8"))
    fids, cors = info["train_classes"], info["corruptions"]
    out = {}
    for cor in cors:
        proto = np.stack([flat[f"train|{f}|proto"] for f in fids]).astype(np.float64)
        draws = np.stack([flat[f"train|{f}|draws"] for f in fids]).astype(np.float64)
        zt = np.stack([flat[f"train|{f}|zt|{cor}"] for f in fids]).astype(np.float64)
        n = len(zt)
        spread = float(np.mean([((zt[i] - zt[j]) ** 2).sum() for i in range(n) for j in range(i + 1, n)]))
        rel = torch.tensor([CORRUPTION_ID[cor]])
        with torch.no_grad():
            zp = tr(torch.tensor(proto, dtype=torch.float32), rel.expand(n)).numpy()
            zd = tr(torch.tensor(draws.reshape(-1, draws.shape[-1]), dtype=torch.float32),
                    rel.expand(draws.shape[0] * draws.shape[1])).numpy().reshape(draws.shape)
        r = zt - zp
        rn = np.sqrt((r ** 2).sum(1) / spread)
        rd = np.sqrt(((zd - zt[:, None]) ** 2).sum(-1) / spread).mean(1)
        out[cor] = {"n_train_classes": n, "spread_pairwise": spread,
                    "r_over_sqrt_spread_prototype": {"mean": float(rn.mean()), "sd": float(rn.std(ddof=1))},
                    "r_over_sqrt_spread_draws": {"mean": float(rd.mean()), "sd": float(rd.std(ddof=1)),
                                                 "M_S": info["M_S"]},
                    "mean_r_over_sqrt_spread": float(np.sqrt((r.mean(0) ** 2).sum() / spread)),
                    "dispersion_r_over_spread": float(((r - r.mean(0)) ** 2).sum(1).mean() / spread)}
    out["_meta"] = {"checkpoint": str(ct.CKPT), "step": step, "ema": ema,
                    "source": "work/coord_transfer_coords.npz (N1 cache)"}
    cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def rows_cifar() -> list[dict]:
    s = load(WORK / "eval_summary.json")
    ct = load(WORK / "coord_transfer.json")
    lora = load(BASE / "lora_test_summary.json")
    if not s:
        return []
    p, m = s["paired"], s["means"]
    het = cifar_hetero()
    test = ct["coordinate_error"]["test"] if ct else {}
    best = min(("nn", "ridge", "kernel"), key=lambda k: test[k]["mean"]) if test else None
    cross = None
    if lora:
        for k in (1, 5, 20):
            for comp in ("full_ft", "src_lora", "lora", "target_only"):
                e = lora["paired"].get(f"{comp} vs transport|K={k}|sw")
                if e and e["hi"] < 0:
                    cross = cross or f"K_T = {k} ({comp} {e['mean']:+.4f})"
    return [{
        "dataset": "CIFAR-100", "relation": "blur / noise / contrast (pooled)",
        "g1": "held-out 3.6 / 3.9 / 2.7 % vs real 51.2 / 34.5 / 70.9 % (80-way, chance 1.25 %); "
              f"{APPX}, tab:cifar-direct-target",
        "g1_ratio": float(np.mean([3.59, 3.85, 2.71]) / np.mean([51.2, 34.5, 70.9])),
        "identity": f"DINO {m['headline.transport|K=pooled|dino']['mean']:.3f} vs real "
                    f"{m['headline.transport|K=pooled|real_dino']['mean']:.3f} (chance 0.010)",
        "source": p.get("headline.wrong_source vs headline.transport|K=pooled|sw"),
        "headroom": None, "headroom_note": "not a CIFAR route (known corruption; see F.1)",
        "coord": test.get("transport"), "coord_best": (best, test[best]) if best else None,
        "retrieval": "62.5 / 59.5 / 49.0 % of 20 (paper, retrieval table)",
        "hetero": {c: v["r_over_sqrt_spread_prototype"]["mean"] for c, v in het.items() if c != "_meta"},
        "crossover": cross or "none up to K_T = 20",
        "sources": "work/eval_summary.json; work/coord_transfer.json; work/cifar_hetero.json; "
                   "baselines lora_test_summary.json; " + APPX}]


def office_row(rel: str, name: str) -> dict | None:
    t = load(WORK / f"office_{rel}_test.json")
    g = load(WORK / f"office_{rel}_direct.json")
    c = load(WORK / f"office_{rel}_coord.json")
    if not t and not c:
        return {"dataset": "Office-Home", "relation": name, "pending": True}
    comps = t["comparisons_positive_favours_correct_transport"] if t else {}
    means = t["means"] if t else {}
    cross = None
    for k in (1, 5, 10):
        for comp in ("full_ft", "target_only"):
            e = comps.get(f"K{k}:{comp}", {}).get("sw")
            if e and e["hi"] < 0:
                cross = cross or f"K_T = {k} ({comp} {e['mean']:+.4f})"
    row = {"dataset": "Office-Home", "relation": name,
           "identity": (f"CLIP {means['K0:correct_transport|identity']:.3f} vs real "
                        f"{means['K0:correct_transport|real_identity']:.3f} (chance 0.015)") if t else "—",
           "source": comps.get("K0:wrong_transport", {}).get("sw"),
           "headroom": comps.get("K0:source_reuse", {}).get("sw"),
           "crossover": cross or ("none up to K_T = 10" if t else "—"),
           "sources": f"work/office_{rel}_test.json, _direct.json, _coord.json"}
    if g:
        gt = g["summary"]["test"]
        row["g1"] = (f"{gt['identity']['mean']:.3f} vs real {gt['real_identity']['mean']:.3f} "
                     f"(65-way, chance 0.015)")
        row["g1_ratio"] = gt["identity"]["mean"] / gt["real_identity"]["mean"]
    if c:
        te = c["test"]
        best = min(("nn", "ridge", "kernel"), key=lambda k: te[k]["error"]["mean"])
        row["coord"] = te["transport"]["error"]
        row["coord_best"] = (best, te[best]["error"])
        row["retrieval"] = (f"{te['transport']['retrieval_top1']['mean']:.2f} of 10 "
                            f"(source reuse {te['source_reuse']['retrieval_top1']['mean']:.2f})")
        row["hetero"] = {name: c["heterogeneity"]["r_over_sqrt_spread_prototype"]["mean"]}
    return row


def rows_office() -> list[dict]:
    rows = []
    p2c = office_row("P2C", "Product→Clipart (paper)")
    paper = {"g1": "1.56 % vs real ≈52 % (65-way, chance 1.5 %); rebuttal draft, E25X (2/4)",
             "g1_ratio": 1.56 / 52.0,
             "identity": "CLIP 1.67 % vs real 52 %; paper",
             "source": {"mean": 0.000425, "lo": 0.000213, "hi": 0.000643},
             "headroom": {"mean": 0.002673, "lo": 0.002270, "hi": 0.003036},
             "crossover": "K_T = 5 (full FT −0.0044)",
             "sources": f"{APPX}, tab:office-distance-paired (DINO-SW); work/office_P2C_coord.json"}
    # the paper's own P->C numbers fill every field the new matched evaluation has not yet
    # produced (office_P2C_test.json comes from run_office.sh, after the E2 jobs)
    for k, v in paper.items():
        if p2c.get(k) in (None, "—") or p2c.get("pending"):
            p2c[k] = v
    p2c.pop("pending", None)
    if not (WORK / "office_P2C_test.json").exists():
        p2c["sources"] = paper["sources"]
    rows.append(p2c)
    for rel, name in (("C2P", "Clipart→Product"), ("P2R", "Product→Real World"),
                      ("P2A", "Product→Art (reduced protocol)")):
        rows.append(office_row(rel, name))
    return rows


BENCH_SETS = {   # benchmarks-session datasets: (label, relations, route-matrix summary)
    "domainnet": ("DomainNet", [("clipart", "real->clipart", "Real→Clipart"),
                                ("painting", "real->painting", "Real→Painting"),
                                ("sketch", "real->sketch", "Real→Sketch")], "e3_test_summary.json"),
    "miniimagenet": ("miniImageNet (E2)", [("gaussian_blur", "clean->gaussian_blur", "clean→blur"),
                                           ("gaussian_noise", "clean->gaussian_noise", "clean→noise"),
                                           ("contrast", "clean->contrast", "clean→contrast")], "e2_test_summary.json"),
}


def rows_bench(ds: str) -> list[dict]:
    label, rels, summary = BENCH_SETS[ds]
    stem = f"{ds}_meta_film_linear_seed12345_step50000"
    g1 = load(BENCH / ds / "g1" / f"test_{stem}.json")
    co = BENCH / ds / "coord"
    err = load(co / f"error_test_{stem}.json")
    ret = load(co / f"retrieval_test_{stem}.json")
    het = load(co / f"hetero_{stem}.json")
    e3 = load(BENCH / ds / "eval" / summary)
    if not g1:
        return []
    rows = []
    for dom, rkey, disp in rels:
        s = g1["summary"]
        gen = s[f"{dom}|direct_target|class_top1"]["mean"]
        real = s[f"{dom}|real|real_class_top1"]["mean"]
        tp = s[f"{dom}|transport_full_source|class_top1"]["mean"]
        row = {"dataset": label, "relation": disp,
               "g1": f"{gen:.3f} vs real {real:.3f} (20-way, chance 0.05)", "g1_ratio": gen / real,
               "identity": f"probe {tp:.3f} vs real {real:.3f} (transport, full source pool)",
               "source": None, "headroom": None, "headroom_note": "route matrix pending",
               "crossover": "route matrix pending",
               "sources": f"benchmarks work/{ds}/g1, work/{ds}/coord"}
        if e3:   # route matrix: feature SW, positive favours meta.transport (bench convention)
            pe, me = e3["paired"], e3["means"]
            ref = "vs meta.transport|K=0|feat_sw"
            row["source"] = pe[f"{dom}|meta.wrong_source|K=0 {ref}"]
            row["headroom"] = pe[f"{dom}|meta.source_reuse|K=0 {ref}"]
            row["identity"] = (f"probe {me[f'{dom}|meta.transport|K=0|class_top1']['mean']:.3f} vs real "
                               f"{real:.3f} (route matrix)")
            cross = None
            for k in (1, 5, 20):
                for comp in ("full_ft", "target_only"):
                    e = pe.get(f"{dom}|meta.{comp}|K={k} {ref}")
                    if e and e["hi"] < 0:
                        cross = cross or f"K_T = {k} ({comp} {e['mean']:+.4f})"
            row["crossover"] = cross or "none up to K_T = 20"
            row["sources"] += f", work/{ds}/eval/{summary}"
        if err:
            e = err["summary"]
            best = min(("nn", "ridge", "kernel"), key=lambda k: e[f"{dom}|{k}"]["mean"])
            row["coord"] = e[f"{dom}|transport"]
            row["coord_best"] = (best, e[f"{dom}|{best}"])
        if ret:
            rr = ret["summary"]
            row["retrieval"] = (f"{rr[f'{dom}|transport|target_top1']['mean']:.2f} of 20 (source reuse "
                                f"{rr[f'{dom}|source_reuse|target_top1']['mean']:.2f})")
        if het:
            row["hetero"] = {rkey: het["relations"][rkey]["residual_norm_over_rms_spread"]["mean"]}
        rows.append(row)
    return rows


def flags(r: dict) -> list[str]:
    f = []
    if r.get("g1_ratio") is not None and r["g1_ratio"] < 0.2:
        f.append("F1")
    if includes0(r.get("source")):
        f.append("F2")
    h = r.get("headroom")
    if h and (h["lo"] <= 0):
        f.append("F3")
    if r.get("coord") and r["coord"]["mean"] > 1:
        f.append("F4")
    if r.get("hetero") and max(r["hetero"].values()) > 1:
        f.append("F5")
    cr = r.get("crossover") or ""
    if cr.startswith("K_T = ") and int(cr.split("=")[1].split()[0]) <= 5:
        f.append("F6")
    return f


def main() -> None:
    rows = rows_cifar() + rows_office() + rows_bench("domainnet") + rows_bench("miniimagenet")
    rows += [{"dataset": d, "relation": rel, "pending": True} for d, rel in
             (("NICO++", "Outdoor→Dim, Outdoor→Autumn"),
              ("E6", "ImageNet→ImageNet-R / Sketch (deferred)"))]
    header = ["dataset", "relation", "G1: identity from direct z_T", "transport identity",
              "source: wrong − correct SW", "headroom: source reuse − transport SW",
              "coord error (transport; best N1)", "retrieval (transport)", "heterogeneity |r|/√spread",
              "few-shot crossover", "failure modes"]
    lines = ["# Failure-mode table (E5)", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        if r.get("pending"):
            lines.append(f"| {r['dataset']} | {r['relation']} | pending |" + " |" * (len(header) - 3))
            continue
        r["flags"] = flags(r)
        co = r.get("coord")
        cb = r.get("coord_best")
        lines.append("| " + " | ".join([
            r["dataset"], r["relation"], r.get("g1", "—"), r.get("identity", "—"),
            ci(r.get("source")), ci(r.get("headroom")) if r.get("headroom") else r.get("headroom_note", "—"),
            (f"{co['mean']:.3f}; {cb[0]} {cb[1]['mean']:.3f}" if co and cb else "—"),
            r.get("retrieval", "—"),
            ", ".join(f"{k} {v:.2f}" for k, v in r["hetero"].items()) if r.get("hetero") else "—",
            r.get("crossover", "—"), ", ".join(r["flags"]) or "none"]) + " |")
    lines += ["", "**Rules (fixed before reading the rows):**", ""]
    lines += [f"- **{k}**: {v}." for k, v in RULES.items()]
    lines += ["", "Units: SW differences are in each dataset's own distribution metric (CIFAR pixel SW; "
              "Office-Home and DomainNet DINO feature SW). Coordinate error: squared distance in "
              "units of the test classes' mean pairwise squared distance between target coordinates "
              "(coord_transfer.py, office_relation.py coord, benchmarks coord step). Heterogeneity: "
              "the same spread over training classes, square-rooted.",
              "", "Sources per row: " + "; ".join(f"{r['dataset']} {r['relation']}: {r.get('sources', 'pending')}"
                                              for r in rows if not r.get("pending"))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "failure_modes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "failure_modes.json").write_text(json.dumps({"rules": RULES, "rows": rows}, indent=1, default=str),
                                            encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

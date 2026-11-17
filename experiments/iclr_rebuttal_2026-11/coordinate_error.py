"""ICLR 2027 rebuttal, E3a: coordinate-space bias-variance check of the new corollary.

With the frozen headline checkpoint (EMA weights; SHA-256 prefix be2b86b158cf), for every
class x corruption of a split we measure squared distances to a reference target
coordinate z_ref = r(200 corrupted target-query images):

    e_K(K)      = E |r(D_T^K) - z_ref|^2       K target images, drawn from a disjoint 50-image pool
    e_tr(M_S)   = E |A r(D_S^M) + b_c - z_ref|^2
    e_raw       = E |r(D_S^64) - z_ref|^2       source coordinate, no transport
    e_wrong     = E |A r(D_S^64 of the next class) + b_c - z_ref|^2
    e_rel       = |b_c - z_ref|^2               relation only

The reference's own sampling noise adds the same constant to every term, so the K at
which e_K falls below e_tr is unaffected by it. The encoder pools by the mean, so each
image is encoded once and any subset's coordinate is rho(mean of its features): exact.
Intervals: class-cluster bootstrap over classes (10,000 resamples, seed 20261020).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / "experiments" / "linear_transport_replacement_2026-09-24"
ENGINE = EXP / "engines" / "current"
CKPT = EXP / "work" / "checkpoints" / "cifar_ds3_step50000.pt"
SPLIT = ENGINE / "artifacts" / "cifar100_domainshift_c3.json"
K_GRID = (1, 2, 5, 10, 20)
MS_GRID = (16, 64, 300)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="+", default=["test", "val", "train"])
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(HERE / "work"))
    a = ap.parse_args()

    os.environ.setdefault("CIFAR100_ROOT", str(Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / "cifar-100-python"))
    sys.path[:0] = [str(ENGINE), str(ENGINE / "scripts")]
    import torch
    from domains.cifar100 import load_cifar100
    from episodes.domainshift import CORRUPTION_ID, DomainShiftLoader, load_domainshift
    from posthoc_controls import load_checkpoint

    dev = torch.device(a.device)
    model, enc, tr, cfg, step, used_ema = load_checkpoint(str(CKPT), dev)
    assert used_ema and step == 50000
    del model
    split = load_domainshift(str(SPLIT))
    raw = load_cifar100()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4321)
    boot_rng = np.random.default_rng(20261020)
    report = {"checkpoint_step": step, "draws": a.draws, "K_grid": K_GRID, "M_S_grid": MS_GRID,
              "reference_images": 200, "K_pool_images": 50, "splits": {}}

    @torch.no_grad()
    def feats(loader, idx, cor):
        x = loader._fetch(np.asarray(idx), cor)
        return torch.cat([enc.per_element(x[j:j + 256]) for j in range(0, len(x), 256)])

    @torch.no_grad()
    def coord(f):
        return enc.pool_head(f.mean(0))

    for which in a.splits:
        loader = DomainShiftLoader(raw, split, which, device=dev, enc_source_images=64,
                                   query_batch=128, seed=4321)
        fids = split.fine_ids(which)
        per_class: dict[int, dict] = {}
        src_feats = {f: feats(loader, split.classes[f].src_support, None) for f in fids}
        for ci, fid in enumerate(fids):
            cs = split.classes[fid]
            nxt = fids[(ci + 1) % len(fids)]
            rec = {}
            for cor in split.config.corruptions:
                rel = torch.tensor([CORRUPTION_ID[cor]], device=dev)
                q = rng.permutation(cs.tgt_query)
                ref_idx, pool_idx = q[:200], np.concatenate([q[200:], cs.tgt_support_reserve])
                f_ref = feats(loader, ref_idx, cor)
                f_pool = feats(loader, pool_idx, cor)
                z_ref = coord(f_ref)
                d2 = lambda z: float((z - z_ref).pow(2).sum())
                e = {}
                for k in K_GRID:
                    e[f"K{k}"] = float(np.mean([d2(coord(f_pool[rng.choice(len(f_pool), k, replace=False)]))
                                                for _ in range(a.draws)]))
                for m in MS_GRID:
                    fs = src_feats[fid]
                    draws = 1 if m >= len(fs) else a.draws
                    vals = []
                    for _ in range(draws):
                        sub = fs if m >= len(fs) else fs[rng.choice(len(fs), m, replace=False)]
                        vals.append(d2(tr(coord(sub).unsqueeze(0), rel).squeeze(0)))
                    e[f"tr_MS{m}"] = float(np.mean(vals))
                raw_vals, wrong_vals = [], []
                for _ in range(a.draws):
                    sub = src_feats[fid][rng.choice(300, 64, replace=False)]
                    raw_vals.append(d2(coord(sub)))
                    sub_w = src_feats[nxt][rng.choice(300, 64, replace=False)]
                    wrong_vals.append(d2(tr(coord(sub_w).unsqueeze(0), rel).squeeze(0)))
                e["raw_MS64"], e["wrong_MS64"] = float(np.mean(raw_vals)), float(np.mean(wrong_vals))
                e["relation_only"] = d2(tr(torch.zeros(1, enc.k, device=dev), rel).squeeze(0))
                h = len(f_ref) // 2
                e["ref_split_half"] = float((coord(f_ref[:h]) - coord(f_ref[h:])).pow(2).sum())
                e["z_ref"] = z_ref.tolist()
                rec[cor] = e
            per_class[fid] = rec
            print(f"{which}: class {ci + 1}/{len(fids)}", flush=True)

        # between-class spread of reference coordinates, the scale for normalising
        summary = {}
        cors = list(split.config.corruptions) + ["all"]
        n = len(fids)
        idx = boot_rng.integers(0, n, size=(10000, n))
        for cor in cors:
            use = split.config.corruptions if cor == "all" else [cor]
            def cls_mean(term):
                return np.array([np.mean([per_class[f][c][term] for c in use]) for f in fids])
            terms = [f"K{k}" for k in K_GRID] + [f"tr_MS{m}" for m in MS_GRID] + \
                    ["raw_MS64", "wrong_MS64", "relation_only", "ref_split_half"]
            s = {}
            for t in terms:
                v = cls_mean(t)
                b = v[idx].mean(1)
                s[t] = dict(mean=float(v.mean()), lo=float(np.percentile(b, 2.5)),
                            hi=float(np.percentile(b, 97.5)))
            tr64 = cls_mean("tr_MS64")
            for k in K_GRID:
                d = cls_mean(f"K{k}") - tr64             # positive: transport is closer
                b = d[idx].mean(1)
                s[f"K{k}_minus_tr64"] = dict(mean=float(d.mean()), lo=float(np.percentile(b, 2.5)),
                                             hi=float(np.percentile(b, 97.5)))
            zr = np.array([[per_class[f][c]["z_ref"] for f in fids] for c in use])   # (cors, n, k)
            between = [float(((zr[c][i] - zr[c][j]) ** 2).sum())
                       for c in range(len(use)) for i in range(n) for j in range(n) if i < j]
            s["between_class_spread"] = float(np.mean(between))
            ks = np.array(K_GRID, float)
            ek = np.array([s[f"K{k}"]["mean"] for k in K_GRID])
            design = np.stack([np.ones_like(ks), 1.0 / ks], 1)
            (bias, var), *_ = np.linalg.lstsq(design, ek, rcond=None)
            et = s["tr_MS64"]["mean"]
            s["fit_eK_a_plus_c_over_K"] = dict(a=float(bias), c=float(var))
            s["K_star_from_fit"] = float(var / (et - bias)) if et > bias else None
            summary[cor] = s
        report["splits"][which] = {"summary": summary, "per_class": per_class}

    (out_dir / "coordinate_error.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["Squared coordinate distances to z_ref, in units of the mean between-class spread "
             "of z_ref within the same relation (raw value of that spread in the last column).", "",
             "| split | relation | e_K K=1 | K=2 | K=5 | K=10 | K=20 | e_tr M_S=16 | 64 | 300 | raw z_S | wrong | rel-only | ref noise | K* | spread |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for which, rep in report["splits"].items():
        for cor, s in rep["summary"].items():
            sc = s["between_class_spread"]
            f3 = lambda t: f"{s[t]['mean'] / sc:.3g}"
            ks = " | ".join(f3(f"K{k}") for k in K_GRID)
            ms = " | ".join(f3(f"tr_MS{m}") for m in MS_GRID)
            kstar = s["K_star_from_fit"]
            lines.append(f"| {which} | {cor} | {ks} | {ms} | {f3('raw_MS64')} | {f3('wrong_MS64')} | "
                         f"{f3('relation_only')} | {f3('ref_split_half')} | "
                         f"{'n/a' if kstar is None else f'{kstar:.2f}'} | {sc:.3g} |")
    (out_dir / "coordinate_error.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

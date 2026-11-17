"""ICLR 2027 rebuttal, N1: non-parametric coordinate transfer (plan section 3, P1; reviewer E25X).

Question: does the learned affine transport z~_T = A z_S + b_c beat simpler source-informed
predictors of the target coordinate that are fitted on training-task pairs only?

With the frozen headline checkpoint (EMA weights; SHA-256 prefix be2b86b158cf) and separately
for each relation c (corruption), three predictors of z_T from z_S:

    nn       mean z_T of the k training classes whose full-pool source coordinates are nearest
    ridge    affine ridge regression z_S -> z_T
    kernel   Gaussian-kernel ridge regression z_S -> z_T

Training pairs. For each of the 60 training classes and each corruption, the target is
z_T = r(all 230 target-query images under that corruption); the inputs are DRAWS source
coordinates z_S = r(64 images drawn from the 300-image source support), the source budget of
the test episodes. Hyperparameters (k, lambda, kernel width) are chosen by leave-one-class-out
on the training classes. No validation or test image is used to fit or select anything.

`fit` writes work/coord_transfer.json (hyperparameters, leave-one-class-out errors, and the
coordinate errors on validation and test classes against the learned transport) and
work/coord_transfer_fit.npz (everything `Predictors` needs). Generation is done by
evaluate_arms.py, which decodes each prediction with the headline generator on the 180
Table 1B test episodes as routes of the `headline` arm (nn_transfer, ridge_transfer,
kernel_transfer).

Coordinate errors are squared distances to z_ref = r(all target-query images), in units of
the mean between-class spread of z_ref within a relation, as in E3a. Intervals: class-cluster
bootstrap (10,000 resamples, seed 20261020).

Usage:  python coord_transfer.py fit [--device cuda]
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
FIT_JSON = HERE / "work" / "coord_transfer.json"
FIT_NPZ = HERE / "work" / "coord_transfer_fit.npz"
METHODS = ("nn", "ridge", "kernel")
DRAWS = 10
M_S = 64
K_GRID = (1, 2, 3, 5, 10)
# extended from 1e-6 after gaussian_blur chose the old minimum for the kernel
LAM_GRID = tuple(float(x) for x in np.logspace(-10, 1, 23))
# widened after the first fit chose 4.0, then the grid maximum, for every relation
WIDTH_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


# ---------------------------------------------------------------------------
# predictors (numpy only, so evaluate_arms.py can import them without the engine)
# ---------------------------------------------------------------------------

def _ridge_fit(x, y, lam):
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    n, d = xc.shape
    scale = np.trace(xc.T @ xc) / (n * d)
    w = np.linalg.solve(xc.T @ xc + lam * scale * n * np.eye(d), xc.T @ yc)
    return dict(w=w, mx=mx, my=my)


def _ridge_predict(p, x):
    return (x - p["mx"]) @ p["w"] + p["my"]


def _sqdist(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0)


def _median_width(x):
    d = np.sqrt(_sqdist(x, x))
    return float(np.median(d[np.triu_indices(len(x), 1)]))


def _kernel_fit(x, y, lam, width):
    my = y.mean(0)
    kxx = np.exp(-_sqdist(x, x) / (2 * width ** 2))
    n = len(x)
    alpha = np.linalg.solve(kxx + lam * n * np.eye(n), y - my)
    return dict(x=x, alpha=alpha, my=my, width=width)


def _kernel_predict(p, x):
    k = np.exp(-_sqdist(x, p["x"]) / (2 * p["width"] ** 2))
    return k @ p["alpha"] + p["my"]


def _nn_predict(proto, targets, x, k):
    d = _sqdist(x, proto)
    idx = np.argsort(d, 1)[:, :k]
    return targets[idx].mean(1)


class Predictors:
    """Fitted per-relation predictors, rebuilt from coord_transfer_fit.npz."""

    def __init__(self, npz: Path = FIT_NPZ, meta: Path = FIT_JSON):
        data = np.load(npz)
        info = json.loads(meta.read_text(encoding="utf-8"))
        self.cors = info["corruptions"]
        self.chosen = info["chosen"]
        self.fits = {}
        for cor in self.cors:
            xs, yt = data[f"{cor}_zs_draws"], data[f"{cor}_zt_draws"]
            proto, targ = data[f"{cor}_proto"], data[f"{cor}_zt_class"]
            ch = self.chosen[cor]
            self.fits[cor] = dict(
                nn=("nn", proto, targ, ch["nn"]["k"]),
                ridge=_ridge_fit(xs, yt, ch["ridge"]["lam"]),
                kernel=_kernel_fit(xs, yt, ch["kernel"]["lam"], ch["kernel"]["width"]))

    def predict(self, method: str, z_s: np.ndarray, cor: str) -> np.ndarray:
        x = np.atleast_2d(np.asarray(z_s, dtype=np.float64))
        f = self.fits[cor][method]
        if method == "nn":
            _, proto, targ, k = f
            return _nn_predict(proto, targ, x, k)
        if method == "ridge":
            return _ridge_predict(f, x)
        return _kernel_predict(f, x)


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------

def loco_select(xs, yt, cls, proto, targ):
    """Leave-one-class-out error of every hyperparameter setting; returns choice and table."""
    classes = np.unique(cls)
    table = {"nn": {}, "ridge": {}, "kernel": {}}
    base_width = _median_width(xs)
    for k in K_GRID:
        errs = []
        for c in classes:
            keep = np.arange(len(proto)) != c
            pred = _nn_predict(proto[keep], targ[keep], xs[cls == c], k)
            errs.append(((pred - yt[cls == c]) ** 2).sum(1).mean())
        table["nn"][str(k)] = float(np.mean(errs))
    for lam in LAM_GRID:
        errs = []
        for c in classes:
            tr_, te = cls != c, cls == c
            p = _ridge_fit(xs[tr_], yt[tr_], lam)
            errs.append(((_ridge_predict(p, xs[te]) - yt[te]) ** 2).sum(1).mean())
        table["ridge"][repr(lam)] = float(np.mean(errs))
    # Kernel ridge: one kernel per width, one eigendecomposition per fold, every lambda at
    # once. alpha = V diag(1 / (s + lam n)) V^T (y - mean y), identical to _kernel_fit.
    d2_all = _sqdist(xs, xs)
    errs_k = {(wm, lam): [] for wm in WIDTH_GRID for lam in LAM_GRID}
    for wm in WIDTH_GRID:
        width = wm * base_width
        k_all = np.exp(-d2_all / (2 * width ** 2))
        for c in classes:
            tr_, te = cls != c, cls == c
            ytr = yt[tr_]
            my = ytr.mean(0)
            s, v = np.linalg.eigh(k_all[np.ix_(tr_, tr_)])
            proj = v.T @ (ytr - my)
            k_te = k_all[np.ix_(te, tr_)] @ v
            n = int(tr_.sum())
            for lam in LAM_GRID:
                pred = k_te @ (proj / (s + lam * n)[:, None]) + my
                errs_k[(wm, lam)].append(((pred - yt[te]) ** 2).sum(1).mean())
    for (wm, lam), errs in errs_k.items():
        table["kernel"][f"{wm}|{lam!r}"] = float(np.mean(errs))
    k_best = min(table["nn"], key=table["nn"].get)
    lam_best = min(table["ridge"], key=table["ridge"].get)
    kern_best = min(table["kernel"], key=table["kernel"].get)
    wm, lam_k = kern_best.split("|")
    chosen = {"nn": {"k": int(k_best), "loco_err": table["nn"][k_best]},
              "ridge": {"lam": float(lam_best), "loco_err": table["ridge"][lam_best]},
              "kernel": {"lam": float(lam_k), "width": float(wm) * base_width,
                         "width_multiple": float(wm), "median_width": base_width,
                         "loco_err": table["kernel"][kern_best]}}
    # a choice on the edge of its grid is a warning sign, not a result
    edges = {"nn": str(K_GRID[-1]), "ridge_lo": repr(LAM_GRID[0]), "ridge_hi": repr(LAM_GRID[-1])}
    chosen["grid_edge_warnings"] = [n for n, hit in (
        ("nn k at grid maximum", k_best == edges["nn"]),
        ("ridge lambda at grid minimum", lam_best == edges["ridge_lo"]),
        ("ridge lambda at grid maximum", lam_best == edges["ridge_hi"]),
        ("kernel lambda at grid edge", lam_k in (repr(LAM_GRID[0]), repr(LAM_GRID[-1]))),
        ("kernel width at grid edge", float(wm) in (WIDTH_GRID[0], WIDTH_GRID[-1]))) if hit]
    return chosen, table


def fit(a) -> None:
    os.environ.setdefault("CIFAR100_ROOT", str(Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / "cifar-100-python"))
    sys.path[:0] = [str(ENGINE), str(ENGINE / "scripts")]
    import hashlib
    import torch
    from domains.cifar100 import load_cifar100
    from episodes.domainshift import CORRUPTION_ID, DomainShiftLoader, load_domainshift
    from posthoc_controls import load_checkpoint

    assert hashlib.sha256(CKPT.read_bytes()).hexdigest().startswith("be2b86b158cf")
    dev = torch.device(a.device)
    model, enc, tr, cfg, step, used_ema = load_checkpoint(str(CKPT), dev)
    assert used_ema and step == 50000
    del model
    split = load_domainshift(str(SPLIT))
    raw = load_cifar100()
    cors = list(split.config.corruptions)
    rng = np.random.default_rng(20261111)
    torch.manual_seed(20261111)

    @torch.no_grad()
    def feats(loader, idx, cor):
        x = loader._fetch(np.asarray(idx), cor)
        return torch.cat([enc.per_element(x[j:j + 256]) for j in range(0, len(x), 256)])

    @torch.no_grad()
    def coord(f):
        return enc.pool_head(f.mean(0))

    def collect(which):
        """Per class: full-pool z_S, DRAWS z_S of M_S images, and z_T per corruption."""
        loader = DomainShiftLoader(raw, split, which, device=dev, enc_source_images=M_S,
                                   query_batch=128, seed=4321)
        out = {}
        for fid in split.fine_ids(which):
            cs = split.classes[fid]
            fs = feats(loader, cs.src_support, None)
            assert len(fs) == 300
            draws = [coord(fs[rng.choice(len(fs), M_S, replace=False)]).cpu().numpy()
                     for _ in range(DRAWS)]
            zt = {cor: coord(feats(loader, cs.tgt_query, cor)).cpu().numpy() for cor in cors}
            out[fid] = dict(proto=coord(fs).cpu().numpy(), draws=np.stack(draws), zt=zt)
        print(f"{which}: {len(out)} classes encoded", flush=True)
        return out

    cache = HERE / "work" / "coord_transfer_coords.npz"   # encoding is the slow part
    if cache.exists():
        flat = np.load(cache)
        data = {}
        for key in flat.files:
            which, fid, field, *rest = key.split("|")
            rec = data.setdefault(which, {}).setdefault(int(fid), {"zt": {}})
            if field == "zt":
                rec["zt"][rest[0]] = flat[key]
            else:
                rec[field] = flat[key]
        print(f"loaded cached coordinates from {cache.name}", flush=True)
    else:
        data = {w: collect(w) for w in ("train", "val", "test")}
        flat = {}
        for which, recs in data.items():
            for fid, rec in recs.items():
                flat[f"{which}|{fid}|proto"] = rec["proto"]
                flat[f"{which}|{fid}|draws"] = rec["draws"]
                for cor, z in rec["zt"].items():
                    flat[f"{which}|{fid}|zt|{cor}"] = z
        np.savez(cache, **flat)
    train_fids = split.fine_ids("train")
    assert len(train_fids) == 60
    assert not set(train_fids) & set(split.fine_ids("test")), "train and test classes overlap"

    npz, chosen, loco = {}, {}, {}
    for cor in cors:
        xs = np.concatenate([data["train"][f]["draws"] for f in train_fids]).astype(np.float64)
        yt = np.concatenate([np.repeat(data["train"][f]["zt"][cor][None], DRAWS, 0)
                             for f in train_fids]).astype(np.float64)
        cls = np.repeat(np.arange(len(train_fids)), DRAWS)
        proto = np.stack([data["train"][f]["proto"] for f in train_fids]).astype(np.float64)
        targ = np.stack([data["train"][f]["zt"][cor] for f in train_fids]).astype(np.float64)
        chosen[cor], loco[cor] = loco_select(xs, yt, cls, proto, targ)
        npz.update({f"{cor}_zs_draws": xs, f"{cor}_zt_draws": yt,
                    f"{cor}_proto": proto, f"{cor}_zt_class": targ})
        print(f"{cor}: {json.dumps({m: chosen[cor][m] for m in METHODS})}", flush=True)
    FIT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FIT_NPZ, **npz)
    meta = {"checkpoint": str(CKPT), "checkpoint_step": step, "corruptions": cors,
            "draws_per_class": DRAWS, "M_S": M_S, "train_classes": train_fids,
            "chosen": chosen, "loco_tables": loco,
            "grids": {"k": K_GRID, "lambda": LAM_GRID, "width_multiple": WIDTH_GRID}}
    FIT_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pred = Predictors()

    # coordinate errors on held-out classes, paired against the learned transport
    boot_rng = np.random.default_rng(20261020)
    report = {}
    for which in ("val", "test"):
        fids = split.fine_ids(which)
        n = len(fids)
        idx = boot_rng.integers(0, n, size=(10000, n))
        per = {m: np.zeros((n, len(cors))) for m in ("transport", "relation_only") + METHODS}
        spread = []
        for j, cor in enumerate(cors):
            rel = torch.tensor([CORRUPTION_ID[cor]], device=dev)
            zr = np.stack([data[which][f]["zt"][cor] for f in fids])
            spread.append(np.mean([((zr[i] - zr[l]) ** 2).sum() for i in range(n)
                                   for l in range(i + 1, n)]))
            for i, f in enumerate(fids):
                zs = data[which][f]["draws"]
                with torch.no_grad():
                    zt_tr = tr(torch.as_tensor(zs, device=dev), rel.expand(len(zs))).cpu().numpy()
                    z_rel = tr(torch.zeros(1, enc.k, device=dev), rel).cpu().numpy()
                d2 = lambda z: float(((z - zr[i]) ** 2).sum(-1).mean())
                per["transport"][i, j] = d2(zt_tr)
                per["relation_only"][i, j] = d2(z_rel)
                for m in METHODS:
                    per[m][i, j] = d2(pred.predict(m, zs, cor))
        unit = float(np.mean(spread))
        rep = {"between_class_spread": unit, "spread_by_relation": dict(zip(cors, map(float, spread)))}
        for m, v in per.items():
            c = v.mean(1) / unit
            b = c[idx].mean(1)
            rep[m] = dict(mean=float(c.mean()), lo=float(np.percentile(b, 2.5)),
                          hi=float(np.percentile(b, 97.5)),
                          by_relation={cor: float(v[:, j].mean() / unit) for j, cor in enumerate(cors)})
            if m != "transport":
                d = c - per["transport"].mean(1) / unit       # positive: transport is closer
                b = d[idx].mean(1)
                rep[f"{m}_minus_transport"] = dict(
                    mean=float(d.mean()), lo=float(np.percentile(b, 2.5)),
                    hi=float(np.percentile(b, 97.5)),
                    resolved=bool(np.percentile(b, 2.5) > 0 or np.percentile(b, 97.5) < 0))
        report[which] = rep
    meta["coordinate_error"] = report
    FIT_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lines = ["| split | route | error (spread units) | 95% CI | minus transport | 95% CI |",
             "|---|---|---|---|---|---|"]
    for which, rep in report.items():
        for m in ("transport",) + METHODS + ("relation_only",):
            r = rep[m]
            dd = rep.get(f"{m}_minus_transport")
            diff = "" if dd is None else f"{dd['mean']:+.3f} | [{dd['lo']:+.3f}, {dd['hi']:+.3f}]"
            lines.append(f"| {which} | {m} | {r['mean']:.3f} | [{r['lo']:.3f}, {r['hi']:.3f}] | "
                         + (diff or " | "))
    (HERE / "work" / "coord_transfer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("fit",))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    fit(a)


if __name__ == "__main__":
    main()

"""Non-parametric coordinate transfer on the benchmarks (plan section 3, P1; reviewer E25X).

For one trained Meta-Diff checkpoint, and separately for each relation c, three predictors of
the target coordinate from the source coordinate, fitted on the checkpoint's own training
classes only and decoded by the same Meta-Diff generator:

    nn      mean z_T of the k training classes whose full-pool source coordinates are nearest
    ridge   affine ridge regression z_S -> z_T
    kernel  Gaussian-kernel ridge regression z_S -> z_T

Training pairs: per training class, DRAWS source coordinates z_S = r(M_S = 16 source images,
the deployment budget) and one target coordinate z_T = r(every image of the class in the
target domain). Hyperparameters by leave-one-class-out on the training classes.

The numpy predictor and selection functions are copied verbatim from the coordinating
session's experiments/iclr_rebuttal_2026-11/coord_transfer.py (2026-11-11), so the CIFAR
and benchmark versions share one definition; only the data collection differs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402

METHODS = ("nn", "ridge", "kernel")
DRAWS = 10
K_GRID = (1, 2, 3, 5, 10)
LAM_GRID = tuple(float(x) for x in np.logspace(-6, 1, 15))
WIDTH_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
SOURCE_CAP = 256          # images per class for the full-pool source prototype


# ---- copied from iclr_rebuttal_2026-11/coord_transfer.py -----------------------------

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


def loco_select(xs, yt, cls, proto, targ):
    """Leave-one-class-out error of every hyperparameter setting; returns choice and table."""
    classes = np.unique(cls)
    table = {"nn": {}, "ridge": {}, "kernel": {}}
    base_width = _median_width(xs)
    for k in K_GRID:
        if k >= len(classes):
            continue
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
    for wm in WIDTH_GRID:
        width = wm * base_width
        for lam in LAM_GRID:
            errs = []
            for c in classes:
                tr_, te = cls != c, cls == c
                p = _kernel_fit(xs[tr_], yt[tr_], lam, width)
                errs.append(((_kernel_predict(p, xs[te]) - yt[te]) ** 2).sum(1).mean())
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
    k_max = str(max(int(k) for k in table["nn"]))
    chosen["grid_edge_warnings"] = [n for n, hit in (
        ("nn k at grid maximum", k_best == k_max),
        ("ridge lambda at grid minimum", lam_best == repr(LAM_GRID[0])),
        ("ridge lambda at grid maximum", lam_best == repr(LAM_GRID[-1])),
        ("kernel lambda at grid edge", lam_k in (repr(LAM_GRID[0]), repr(LAM_GRID[-1]))),
        ("kernel width at grid edge", float(wm) in (WIDTH_GRID[0], WIDTH_GRID[-1]))) if hit]
    return chosen, table


# ---- benchmark data collection --------------------------------------------------------

class Predictors:
    def __init__(self, fit: dict, arrays: dict):
        self.n_rel = fit["n_relations"]
        self.chosen = fit["chosen"]
        self.fits = {}
        for c in range(self.n_rel):
            xs, yt = arrays[f"{c}_zs_draws"], arrays[f"{c}_zt_draws"]
            ch = self.chosen[str(c)]
            self.fits[c] = dict(
                nn=(arrays[f"{c}_proto"], arrays[f"{c}_zt_class"], ch["nn"]["k"]),
                ridge=_ridge_fit(xs, yt, ch["ridge"]["lam"]),
                kernel=_kernel_fit(xs, yt, ch["kernel"]["lam"], ch["kernel"]["width"]))

    def predict(self, method: str, z_s: np.ndarray, c: int) -> np.ndarray:
        x = np.atleast_2d(np.asarray(z_s, dtype=np.float64))
        f = self.fits[int(c)][method]
        if method == "nn":
            proto, targ, k = f
            return _nn_predict(proto, targ, x, k)
        if method == "ridge":
            return _ridge_predict(f, x)
        return _kernel_predict(f, x)


def encode_rows(enc, loader, rows, bs: int = 64):
    """r(images) over any number of images, via the encoder's streaming pool."""
    import torch
    stream = enc.stream()
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            stream.add(loader.fetch_rows(rows[i:i + bs]))
        return stream.finalize()


def fit_predictors(ckpt_path: Path, enc, table, loader, train_classes: list[str]) -> Predictors:
    """Fit (or load) the three predictors for one checkpoint; cached beside the checkpoint's
    evaluation outputs under work/<dataset>/coord/."""
    import torch
    out = bc.WORK / table.name / "coord" / ckpt_path.stem
    jpath, npath = out.with_suffix(".json"), out.with_suffix(".npz")
    if jpath.exists() and npath.exists():
        fit = json.loads(jpath.read_text(encoding="utf-8"))
        assert fit["train_classes"] == train_classes
        return Predictors(fit, dict(np.load(npath)))
    rng = np.random.default_rng([bc.POOL_SEED, 11])
    n_rel = len(table.targets)
    arrays, chosen, loco = {}, {}, {}
    data = {}
    for cls in train_classes:
        src = table.rows(cls, table.source)
        proto_rows = src if len(src) <= SOURCE_CAP else np.sort(rng.choice(src, SOURCE_CAP, replace=False))
        proto = encode_rows(enc, loader, proto_rows).cpu().numpy()
        draws = np.stack([encode_rows(enc, loader, np.sort(rng.choice(src, bc.PROTOCOL["m_s"], replace=False)))
                          .cpu().numpy() for _ in range(DRAWS)])
        zt = [encode_rows(enc, loader, table.rows(cls, d)).cpu().numpy() for d in table.targets]
        data[cls] = dict(proto=proto, draws=draws, zt=zt)
    for c in range(n_rel):
        xs = np.concatenate([data[k]["draws"] for k in train_classes]).astype(np.float64)
        yt = np.concatenate([np.repeat(data[k]["zt"][c][None], DRAWS, 0) for k in train_classes]).astype(np.float64)
        cls_idx = np.repeat(np.arange(len(train_classes)), DRAWS)
        proto = np.stack([data[k]["proto"] for k in train_classes]).astype(np.float64)
        targ = np.stack([data[k]["zt"][c] for k in train_classes]).astype(np.float64)
        chosen[str(c)], loco[str(c)] = loco_select(xs, yt, cls_idx, proto, targ)
        arrays.update({f"{c}_zs_draws": xs, f"{c}_zt_draws": yt, f"{c}_proto": proto,
                       f"{c}_zt_class": targ})
    fit = {"checkpoint": str(ckpt_path), "train_classes": train_classes, "n_relations": n_rel,
           "relations": table.relation_names, "draws_per_class": DRAWS, "M_S": bc.PROTOCOL["m_s"],
           "source_cap": SOURCE_CAP, "chosen": chosen, "loco_tables": loco,
           "grids": {"k": K_GRID, "lambda": LAM_GRID, "width_multiple": WIDTH_GRID},
           "copied_from": "experiments/iclr_rebuttal_2026-11/coord_transfer.py (numpy functions)"}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, **arrays)
    bc.write_json(jpath, fit)
    del torch
    return Predictors(fit, arrays)

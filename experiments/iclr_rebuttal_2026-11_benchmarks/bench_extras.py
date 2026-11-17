"""Extras for E5 (NICO++), E6 and the cross-relation tables, requested by the coordinating
session on 2026-11-12. Kept apart from bench_eval.py, which running evaluations import.

    hetero DATASET --ckpt STEM
        Relation heterogeneity, per relation, on training classes only (no held-out image):
        the residual of the checkpoint's own fitted relation, z_T - (A z_S + b_c), per
        training class, in units of that relation's between-class spread of z_T. Inputs: the
        coordinate pairs cached by the coord step (coord/<STEM>.npz): z_S as the class
        prototype (up to 256 source images) and as 10 draws of M_S = 16; z_T from all of the
        class's target images. CPU.
    coordx DATASET --ckpt STEM [--split test] [--repeats 4] [--device cpu]
        Coordinate retrieval on the held-out episodes. Target retrieval: is the class whose
        G1 coordinate r(target_support_order + target_rest) lies nearest to a route's
        predicted coordinate the requested class (among the split's classes, same relation)?
        Source retrieval: is the class whose 64-image source coordinate lies nearest to the
        episode's M_S = 16 source coordinate the episode's class? Also the coord step's
        squared error, in the same between-class-spread units. CPU by default.
    msweep DATASET --ckpt STEM [--split test] [--repeats 4] [--budgets 1,4,16,64] --tag TAG
        Generation-level source-budget sweep (E5): transport and source reuse decoded from
        nested source sets (the first M of the episode's 16-image draw; M = 64 adds the rest
        of the 64-image held-out pool), on the route matrix's episodes and noise seeds.
        Samples are saved per episode as uint8 npz, like the route matrix. GPU.
    cost DATASET --tag TAG
        Cost table per arm from a route matrix: training wall time, update count, trainable
        parameters, generation time per 96 samples, target-only adaptation time per K_T, and
        the auxiliary pretrained models (evaluation only).

Intervals: class-cluster bootstrap, 10,000 resamples (bench_score.class_boot). One training
seed (12345) on the new benchmarks: the plan's three seeds are "where feasible" and were
not feasible by 16 Nov.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402

SEED_NOTE = ("one training seed (12345); the plan's three seeds are 'where feasible' and "
             "were not feasible by 16 Nov")
LOWER = ("pixel_sw", "pixel_mmd", "feat_sw", "feat_mmd")
HIGHER = ("class_top1", "class_top1_zeroshot", "target_share")
DATASET_NOTES = {
    "nico": ("NICO++ (nico_outdoor_v1): Outdoor->Dim and Outdoor->Autumn. The plan's example relations, "
             "Outdoor->Indoor and Autumn->Winter, do not exist in the public NICO++ release; Dim and Autumn are "
             "the nearest substitutes (the data preparation, DATA_STATUS.md)."),
    "e6": ("E6 (e6_imagenet_v1): ImageNet-1K photographs -> ImageNet-R and -> ImageNet-Sketch, variant B: "
           "ImageNet-R without the files it shares with ImageNet-Sketch. Class names are WordNet ids, so CLIP "
           "zero-shot carries no meaning; the linear probe is the instrument."),
}


def note(dataset: str) -> str:
    return " ".join(x for x in (DATASET_NOTES.get(dataset, ""), SEED_NOTE + ".") if x)


def _stats(v) -> dict:
    v = np.asarray(v, dtype=float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                median=float(np.median(v)), min=float(v.min()), max=float(v.max()), n=int(len(v)))


def _fmt(s: dict | None) -> str:
    return "n/a" if s is None else f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"


DIRECT_CAVEAT = ("direct arm: it has no target-coordinate objective (its encoder only ever encodes source "
                 "sets), so its 'z_T' is its encoder applied to target images, and the numbers measure the "
                 "gap between its conditioning A z_S + b_c and that reading, not a prediction error of a "
                 "trained target coordinate")


def _arm_any(dataset: str, ckpt: str, dev):
    """The checkpoint's own arm (meta or direct), read from its stored metadata."""
    import torch
    from bench_eval import Arm, resolve_ckpt
    path = resolve_ckpt(dataset, ckpt)
    kind = torch.load(path, map_location="cpu", weights_only=False)["bench"]["arm"]
    return Arm(kind, path, dev)


# --------------------------------------------------------------------------------------
# relation heterogeneity
# --------------------------------------------------------------------------------------

def cmd_hetero(a) -> None:
    import torch
    torch.set_num_threads(a.threads)
    arm = _arm_any(a.dataset, a.ckpt, torch.device("cpu"))
    path = arm.path
    fj = bc.WORK / a.dataset / "coord" / f"{path.stem}.json"
    fn = fj.with_suffix(".npz")
    assert fj.exists() and fn.exists(), f"run the coord step on {path.stem} first ({fj})"
    fit = json.loads(fj.read_text(encoding="utf-8"))
    assert fit["train_classes"] == arm.bench["train_classes"], "coordinate cache of another class set"
    arr = dict(np.load(fn))
    classes, D = fit["train_classes"], int(fit["draws_per_class"])

    def T(z: np.ndarray, c: int) -> np.ndarray:
        with torch.no_grad():
            return arm.tr(torch.as_tensor(z, dtype=torch.float32), torch.tensor(c)).double().numpy()

    out = {"dataset": a.dataset, "checkpoint": str(path), "step": arm.step, "arm": arm.kind,
           "n_train_classes": len(classes), "draws_per_class": D, "M_S_draws": fit["M_S"],
           "source_cap": fit["source_cap"], "relations": {}, "notes": note(a.dataset),
           "caveat": DIRECT_CAVEAT if arm.kind == "direct" else None,
           "definition": ("per training class i: r_i = z_T,i - (A z_S,i + b_c), z_T,i from all of the "
                          "class's target images; spread_c = mean over pairs of training classes of "
                          "|z_T,i - z_T,j|^2 within relation c. Headline: |r_i| / sqrt(spread_c), "
                          "mean and SD over training classes (z_S = class prototype). Also: the "
                          "same with z_S from M_S = 16 draws (mean over 10 draws of |r|), |r|^2 / "
                          "spread_c (the coord step's error unit), the norm of the mean residual, "
                          "the dispersion of r around its mean, and the leave-one-class-out errors "
                          "of the nearest-neighbour, ridge and kernel predictors at their chosen "
                          "hyperparameters (squared error of a held-out training class's z_T from "
                          "M_S = 16 draws, over spread_c).")}
    md = [f"# Relation heterogeneity, {a.dataset}: {path.name} ({arm.kind}, step {arm.step})", "",
          f"{len(classes)} training classes; residual of the fitted relation in between-class-spread "
          "units. Training classes only.", "",
          "| relation | |r| / sqrt(spread), prototype: mean (SD) | same, M_S = 16 draws | |r|^2 / spread, prototype: mean (SD) | |mean r| / sqrt(spread) | dispersion of r / spread | LOCO err / spread: nn / ridge / kernel |",
          "|---|---|---|---|---|---|---|"]
    for c, rel in enumerate(fit["relations"]):
        proto, zt = arr[f"{c}_proto"], arr[f"{c}_zt_class"]
        draws = arr[f"{c}_zs_draws"].reshape(len(classes), D, -1)
        assert len(zt) == len(classes) == len(proto)
        d2 = ((zt[:, None] - zt[None]) ** 2).sum(-1)
        spread = float(d2[np.triu_indices(len(zt), 1)].mean())
        r = zt - T(proto, c)
        rn = np.linalg.norm(r, axis=1)
        rd = np.stack([np.linalg.norm(zt - T(draws[:, j], c), axis=1) for j in range(D)], 1).mean(1)
        rbar = r.mean(0)
        rel_out = dict(
            between_class_spread=spread,
            residual_norm_over_rms_spread=_stats(rn / np.sqrt(spread)),
            residual_norm_over_rms_spread_ms16=_stats(rd / np.sqrt(spread)),
            residual_sq_over_spread=_stats(rn ** 2 / spread),
            mean_residual_norm_over_rms_spread=float(np.linalg.norm(rbar) / np.sqrt(spread)),
            residual_dispersion_sq_over_spread=float(((r - rbar) ** 2).sum(1).mean() / spread),
            loco_err_over_spread={m: float(fit["chosen"][str(c)][m]["loco_err"] / spread)
                                  for m in ("nn", "ridge", "kernel")},
            loco_chosen={m: {k: v for k, v in fit["chosen"][str(c)][m].items() if k != "loco_err"}
                         for m in ("nn", "ridge", "kernel")},
            per_class={cls: dict(residual_norm_over_rms_spread=float(rn[i] / np.sqrt(spread)),
                                 residual_norm_over_rms_spread_ms16=float(rd[i] / np.sqrt(spread)))
                       for i, cls in enumerate(classes)})
        out["relations"][rel] = rel_out
        s, s16, sq = (rel_out["residual_norm_over_rms_spread"], rel_out["residual_norm_over_rms_spread_ms16"],
                      rel_out["residual_sq_over_spread"])
        lo = rel_out["loco_err_over_spread"]
        md.append(f"| {rel} | {s['mean']:.3f} ({s['sd']:.3f}) | {s16['mean']:.3f} ({s16['sd']:.3f}) | "
                  f"{sq['mean']:.3f} ({sq['sd']:.3f}) | {rel_out['mean_residual_norm_over_rms_spread']:.3f} | "
                  f"{rel_out['residual_dispersion_sq_over_spread']:.3f} | "
                  f"{lo['nn']:.3f} / {lo['ridge']:.3f} / {lo['kernel']:.3f} |")
    md += ["", out["definition"]] + (["", DIRECT_CAVEAT + "."] if arm.kind == "direct" else []) + ["", note(a.dataset)]
    dst = bc.WORK / a.dataset / "coord" / f"hetero_{path.stem}.json"
    bc.write_json(dst, out)
    dst.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[4:6 + len(fit["relations"])]))
    print(f"wrote {dst}")


# --------------------------------------------------------------------------------------
# E4 versus n, coordinate side
# --------------------------------------------------------------------------------------

def cmd_curve(a) -> None:
    """One table over models (E4: n training classes) from their retrieval_ and hetero_ outputs."""
    cd = bc.WORK / a.dataset / "coord"
    targets = list(bc.DATASETS[a.dataset]["targets"])
    entries = []
    for spec in a.models:
        n, stem = spec.split(":", 1)
        ret = json.loads((cd / f"retrieval_{a.split}_{stem}.json").read_text(encoding="utf-8"))
        het = json.loads((cd / f"hetero_{stem}.json").read_text(encoding="utf-8"))
        assert ret["step"] == het["step"] and ret.get("arm") == het.get("arm"), stem
        entries.append((int(n), stem, ret, het))
    entries.sort(key=lambda e: (-e[0], e[2]["arm"] != "meta"))
    out = {"dataset": a.dataset, "split": a.split, "models": [], "notes": note(a.dataset),
           "units": ("err: squared distance to the held-out G1 coordinate over the mean between-class "
                     "spread of the test classes' G1 coordinates (coord step units); top-1: nearest "
                     "G1 coordinate among the test classes is the requested one; heterogeneity: "
                     "|z_T - (A z_S + b_c)| / sqrt(training-class spread), mean (SD) over training "
                     "classes; LOCO: leave-one-training-class-out squared error / training spread")}
    md = [f"# Coordinate analysis versus n, {a.dataset} {a.split}", "",
          "Held-out test classes for err and top-1 (class-cluster bootstrap, 10,000 resamples); training "
          "classes for heterogeneity and LOCO. CPU.", "",
          "| n | arm | step | relation | transport err | transport top-1 | nn / ridge / kernel err | source top-1 | heterogeneity mean (SD) | LOCO nn / ridge / kernel |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, stem, ret, het in entries:
        S, meta = ret["summary"], ret["arm"] == "meta"
        rec = {"n_train_classes": n, "checkpoint": stem, "arm": ret["arm"], "step": ret["step"],
               "relations": {}}
        for i, dom in enumerate(targets + ["pooled"]):
            g = lambda k: S.get(f"{dom}|{k}")
            h = het["relations"][list(het["relations"])[i]] if dom != "pooled" else None
            rec["relations"][dom] = dict(
                transport_err=g("transport|err"), transport_top1=g("transport|target_top1"),
                predictor_err={m: g(f"{m}|err") for m in ("nn", "ridge", "kernel")} if meta else None,
                source_top1=g("source|source_top1"),
                heterogeneity=None if h is None else h["residual_norm_over_rms_spread"],
                loco_err_over_spread=None if h is None else h.get("loco_err_over_spread"))
            r = rec["relations"][dom]
            pe = " / ".join(f"{r['predictor_err'][m]['mean']:.3f}" for m in ("nn", "ridge", "kernel")) if meta else "–"
            he = "" if h is None else f"{h['residual_norm_over_rms_spread']['mean']:.3f} ({h['residual_norm_over_rms_spread']['sd']:.3f})"
            lo = "" if h is None or not meta else " / ".join(f"{h['loco_err_over_spread'][m]:.3f}" for m in ("nn", "ridge", "kernel"))
            md.append(f"| {n} | {ret['arm']} | {ret['step']} | {dom} | {_fmt(r['transport_err'])} | "
                      f"{_fmt(r['transport_top1'])} | {pe} | {_fmt(r['source_top1'])} | {he} | {lo} |")
        out["models"].append(rec)
    md += ["", out["units"] + ".", "", "Direct rows: " + DIRECT_CAVEAT + ".", "", note(a.dataset)]
    dst = cd / f"{a.name}_{a.split}.json"
    bc.write_json(dst, out)
    dst.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(l for l in md if "| pooled |" in l))
    print(f"wrote {dst}")


# --------------------------------------------------------------------------------------
# coordinate retrieval
# --------------------------------------------------------------------------------------

def cmd_coordx(a) -> None:
    import torch
    from bench_coord import encode_rows, fit_predictors
    from bench_eval import g1_support_ids
    from bench_score import class_boot
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    table = bc.load_table(a.dataset)
    pools = bc.load_pools(table)
    Loader = bc.make_loader_class()
    loader = Loader(table, a.split, dev, pools=pools).to_device()
    arm = _arm_any(a.dataset, a.ckpt, dev)
    is_meta = arm.kind == "meta"
    tl = Loader(table, "train", dev, classes=arm.bench["train_classes"]).share_images_with(loader)
    # fitted for both arms: the cached training-class coordinates also feed `hetero`
    preds = fit_predictors(arm.path, arm.enc, table, tl, arm.bench["train_classes"])
    k_eval = tuple(bc.DATASETS[a.dataset]["k_eval"])
    classes = list(table.split[a.split])
    rows_of = lambda ids: [table.id_to_row[s] for s in ids]
    zref = {(cls, c): encode_rows(arm.enc, loader, rows_of(g1_support_ids(pools["pools"][f"{a.split}:{cls}:{c}"])))
            .cpu().numpy() for cls in classes for c in range(len(table.targets))}
    zsrc = {cls: encode_rows(arm.enc, loader, rows_of(pools["pools"][f"{a.split}:{cls}"]["source_support_pool"]))
            .cpu().numpy() for cls in classes}
    spread = {}
    for c in range(len(table.targets)):
        zs_ = np.stack([zref[(cls, c)] for cls in classes])
        d = ((zs_[:, None] - zs_[None]) ** 2).sum(-1)
        spread[c] = float(d[np.triu_indices(len(zs_), 1)].mean())
    unit = float(np.mean(list(spread.values())))
    src_mat = np.stack([zsrc[k] for k in classes])
    rows = []
    for ep in bc.eval_episodes(table, pools, a.split, a.repeats):
        c, cls = ep["relation"], ep["class_name"]
        with torch.no_grad():
            z_s = arm.enc(loader.fetch(ep["source_support_ids"]))
            zz = {"transport": arm.transport(z_s, c).cpu().numpy(), "source_reuse": z_s.cpu().numpy(),
                  "relation_only": arm.transport(torch.zeros_like(z_s), c).cpu().numpy()}
            if is_meta:              # the direct generator is never decoded from these
                for m in ("nn", "ridge", "kernel"):
                    zz[m] = preds.predict(m, z_s.double().cpu().numpy(), c)[0]
                for k in k_eval:
                    zz[f"target_set_K{k}"] = arm.enc(loader.fetch(ep["target_support_order"][:k])).cpu().numpy()
        tgt_mat = np.stack([zref[(k, c)] for k in classes])
        zs_np = z_s.cpu().numpy()
        ds = ((src_mat - zs_np) ** 2).sum(1)
        src_rank = int((ds < ds[classes.index(cls)]).sum())
        for route, z in zz.items():
            dt = ((tgt_mat - z) ** 2).sum(1)
            rank = int((dt < dt[classes.index(cls)]).sum())
            rows.append(dict(episode_id=ep["episode_id"], class_name=cls, relation=c, route=route,
                             target_top1=float(rank == 0), target_rank=rank,
                             err=float(((z - zref[(cls, c)]) ** 2).sum() / unit),
                             source_top1=float(src_rank == 0), source_rank=src_rank))
    summary = {}
    for dom_i, dom in enumerate(list(table.targets) + ["pooled"]):
        sel = [r for r in rows if dom == "pooled" or r["relation"] == dom_i]
        for route in sorted({r["route"] for r in sel}):
            for m in ("target_top1", "err"):
                by = {}
                for r in sel:
                    if r["route"] == route:
                        by.setdefault(r["class_name"], []).append(r[m])
                summary[f"{dom}|{route}|{m}"] = class_boot(by)
        by = {}
        for r in sel:
            if r["route"] == "transport":
                by.setdefault(r["class_name"], []).append(r["source_top1"])
        summary[f"{dom}|source|source_top1"] = class_boot(by)
    stem = Path(arm.path).stem
    out = bc.WORK / a.dataset / "coord" / f"retrieval_{a.split}_{stem}.json"
    bc.write_json(out, dict(dataset=a.dataset, checkpoint=str(arm.path), step=arm.step, arm=arm.kind,
                            n_train_classes=len(arm.bench["train_classes"]), split=a.split,
                            repeats=a.repeats, n_classes=len(classes), chance=1.0 / len(classes),
                            unit_between_class_spread=unit, spread_by_relation=spread,
                            target_reference="r(target_support_order + target_rest), the G1 coordinate",
                            source_reference="r(the 64-image held-out source pool)",
                            caveat=None if is_meta else DIRECT_CAVEAT,
                            summary=summary, rows=rows, notes=note(a.dataset)))
    routes = (["transport", "nn", "ridge", "kernel", "source_reuse", "relation_only"] + [f"target_set_K{k}" for k in k_eval]
              if is_meta else ["transport", "source_reuse", "relation_only"])
    md = [f"# Coordinate retrieval, {a.dataset} {a.split}: {arm.path.name} ({arm.kind}, "
          f"{len(arm.bench['train_classes'])} training classes, step {arm.step})", "",
          f"Target top-1: the nearest G1 coordinate among {len(classes)} classes (same relation) is the "
          f"requested class; chance {1 / len(classes):.3f}. Error: squared distance to the G1 coordinate in "
          f"between-class-spread units. {a.repeats} repeats; class-cluster bootstrap.", "",
          "| relation | route | target top-1 | error |", "|---|---|---|---|"]
    for dom in list(table.targets) + ["pooled"]:
        for route in routes:
            md.append(f"| {dom} | {route} | {_fmt(summary.get(f'{dom}|{route}|target_top1'))} | "
                      f"{_fmt(summary.get(f'{dom}|{route}|err'))} |")
        md.append(f"| {dom} | source retrieval (M_S = 16 vs 64-image source coordinates) | "
                  f"{_fmt(summary.get(f'{dom}|source|source_top1'))} | |")
    md += ([] if is_meta else ["", DIRECT_CAVEAT + "."]) + ["", note(a.dataset)]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for line in md:
        if line.startswith("| pooled"):
            print(line)
    print(f"wrote {out}")


# --------------------------------------------------------------------------------------
# generation-level source-budget sweep
# --------------------------------------------------------------------------------------

def nested_source(ep: dict, pool: list[str], m: int) -> list[str]:
    ss = list(ep["source_support_ids"])
    assert set(ss) <= set(pool), "episode draw outside the held-out pool"
    if m <= len(ss):
        return ss[:m]
    rest = [i for i in pool if i not in set(ss)]
    ids = ss + rest[: m - len(ss)]
    assert len(ids) == m, f"pool has {len(pool)} images, M_S = {m} requested"
    return ids


def cmd_msweep(a) -> None:
    import torch
    import bench_eval as be
    from bench_eval import Arm, append_row, read_rows, resolve_ckpt, safe, save_samples, setup, sync
    if a.smoke:                                   # never reported
        be.N_SAMPLES, be.DDIM_STEPS = 16, 10
    DDIM_STEPS = be.DDIM_STEPS
    dev, table, scorer, loader = setup(a.dataset, a.split, a.device)
    arm = Arm("meta", resolve_ckpt(a.dataset, a.ckpt), dev)
    budgets = [int(x) for x in a.budgets.split(",")]
    rows_path = bc.WORK / a.dataset / "eval" / f"{a.tag}_rows.jsonl"
    done = {r["episode_id"] for r in read_rows(rows_path)}
    eps = scorer.episodes(a.repeats)
    if a.limit:
        eps = eps[: a.limit]
    t_all = time.time()
    for n, ep in enumerate(eps):
        if ep["episode_id"] in done:
            continue
        c, cls, seed = ep["relation"], ep["class_name"], ep["seed"]
        pool = list(scorer.pools["pools"][f"{a.split}:{cls}"]["source_support_pool"])
        common = dict(episode_id=ep["episode_id"], class_name=cls, class_index=ep["class_index"],
                      relation=c, target_domain=ep["target_domain"], repeat=ep["repeat"], seed=seed,
                      arm="meta", checkpoint=arm.path.name, step=arm.step)
        rows, arrays, prev = [], {}, []
        for m in budgets:
            ids = nested_source(ep, pool, m)
            assert ids[: len(prev)] == prev, "source sets are not nested"
            prev = ids
            with torch.no_grad():
                z_s = arm.enc(loader.fetch(ids))
            for route, z in (("transport", arm.transport(z_s, c)), ("source_reuse", z_s)):
                sync(dev)
                t0 = time.perf_counter()
                x = bc.to_uint8(arm.generate(z, seed))
                sync(dev)
                arrays[f"{route}_M{m}"] = x
                rows.append(dict(common, route=route, M_S=m, gen_seconds=time.perf_counter() - t0,
                                 **scorer.score(x, cls, c)))
        save_samples(bc.WORK / a.dataset / "samples" / a.tag / f"{safe(ep['episode_id'])}__meta.npz", arrays,
                     dict(episode=ep, arm="meta", checkpoint=arm.path.name, step=arm.step, M_S=budgets,
                          nesting="first M of the episode's 16-image draw; beyond 16, the rest of the held-out pool in pool order",
                          routes=list(arrays), ddim_steps=DDIM_STEPS))
        for r in rows:
            append_row(rows_path, r)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if (n + 1) % 10 == 0 or n + 1 == len(eps):
            print(f"{a.tag}: episode {n + 1}/{len(eps)} ({(time.time() - t_all) / 60:.1f} min)", flush=True)
    bc.write_json(bc.WORK / a.dataset / "eval" / f"{a.tag}_config.json",
                  dict(checkpoint=str(arm.path), step=arm.step, split=a.split, repeats=a.repeats,
                       budgets=budgets, default_M_S=bc.PROTOCOL["m_s"], notes=note(a.dataset)))
    summarise_msweep(a.dataset, a.tag)


def summarise_msweep(dataset: str, tag: str) -> None:
    from bench_eval import read_rows
    from bench_score import class_boot
    rows = read_rows(bc.WORK / dataset / "eval" / f"{tag}_rows.jsonl")
    assert rows, f"no rows for {tag}"
    doms = sorted({(r["relation"], r["target_domain"]) for r in rows})
    budgets = sorted({r["M_S"] for r in rows})
    key = {(r["episode_id"], r["route"], r["M_S"]): r for r in rows}
    summary = {}
    for dom in [d for _, d in doms] + ["pooled"]:
        sel = [r for r in rows if dom == "pooled" or r["target_domain"] == dom]
        for m in budgets:
            for metric in LOWER + HIGHER:
                if metric not in sel[0]:
                    continue
                for route in ("transport", "source_reuse"):
                    by = {}
                    for r in sel:
                        if r["route"] == route and r["M_S"] == m:
                            by.setdefault(r["class_name"], []).append(r[metric])
                    summary[f"{dom}|M{m}|{route}|{metric}"] = class_boot(by)
                sign = 1.0 if metric in LOWER else -1.0           # positive favours transport
                by = {}
                for r in sel:
                    if r["route"] == "transport" and r["M_S"] == m:
                        o = key[(r["episode_id"], "source_reuse", m)]
                        by.setdefault(r["class_name"], []).append(sign * (o[metric] - r[metric]))
                summary[f"{dom}|M{m}|headroom_vs_source_reuse|{metric}"] = class_boot(by)
    bc.write_json(bc.WORK / dataset / "eval" / f"{tag}_summary.json",
                  dict(summary=summary, budgets=budgets, n_rows=len(rows),
                       headroom_sign="positive favours transport over source reuse",
                       notes=note(dataset)))
    md = [f"# Source-budget sweep, {dataset} ({tag})", "",
          "Transport and source reuse from nested source sets of M_S images, on the route matrix's "
          "episodes and noise seeds. Headroom: source reuse minus transport for SW/MMD, transport minus "
          "source reuse for top-1 and target share (positive favours transport). Class-cluster bootstrap.", ""]
    for metric in ("feat_sw", "pixel_sw", "class_top1", "target_share"):
        md += [f"## {metric}", "", "| relation | M_S | transport | source reuse | headroom |", "|---|---|---|---|---|"]
        for dom in [d for _, d in doms] + ["pooled"]:
            for m in budgets:
                g = lambda k: summary.get(f"{dom}|M{m}|{k}|{metric}")
                md.append(f"| {dom} | {m} | {_fmt(g('transport'))} | {_fmt(g('source_reuse'))} | "
                          f"{_fmt(g('headroom_vs_source_reuse'))} |")
        md.append("")
    md.append(note(dataset))
    (bc.WORK / dataset / "eval" / f"{tag}_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {bc.WORK / dataset / 'eval' / (tag + '_summary.md')}")


# --------------------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------------------

def cmd_cost(a) -> None:
    from bench_eval import read_rows
    ev = bc.WORK / a.dataset / "eval"
    cfg = json.loads((ev / f"{a.tag}_config.json").read_text(encoding="utf-8"))
    rows = read_rows(ev / f"{a.tag}_rows.jsonl")
    evaluator = json.loads((bc.WORK / a.dataset / "evaluator" / f"evaluator_{cfg['split']}.json").read_text(encoding="utf-8"))
    out = {"dataset": a.dataset, "tag": a.tag, "arms": {}, "notes": note(a.dataset),
           "timing_note": "wall times on a GPU shared with other jobs (up to four at once); not clean timings",
           "auxiliary_pretrained_models": {
               "training": "none: phi, the set encoder and the transport are trained from scratch",
               "evaluation_only": {"facebook/dinov2-small": "feature-space SW/MMD and the domain classifier",
                                   "openai/clip-vit-base-patch32": "class probe (top-1) and zero-shot"},
               "evaluator_build_seconds": evaluator.get("build_seconds")}}
    md = [f"# Cost, {a.dataset} ({a.tag})", "",
          "| arm | trainable parameters (phi / encoder / transport) | updates (effective batch 64) | training wall time (h) | route | generation s per 96 samples (DDIM 50) | adaptation s |",
          "|---|---|---|---|---|---|---|"]
    for name, arm in cfg["arms"].items():
        stem = Path(arm["checkpoint"]).stem
        run = stem.rsplit("_step", 1)[0]
        tr = json.loads((bc.WORK / a.dataset / f"train_{run}.json").read_text(encoding="utf-8"))
        p = arm["n_params"]
        a_rows = [r for r in rows if r["arm"] == name]
        routes = {}
        for r in a_rows:
            k = r["route"] if not r.get("K_T") else f"{r['route']}_K{r['K_T']}"
            routes.setdefault(k, []).append(r)
        out["arms"][name] = dict(
            checkpoint=arm["checkpoint"], step=arm["step"], kind=arm["kind"], train_classes=arm["train_classes"],
            trainable_parameters=dict(p, total=int(sum(p.values()))), updates=int(arm["step"]),
            effective_batch=64, training_wall_seconds=tr["wall_seconds"],
            routes={k: dict(gen_seconds=_stats([r["gen_seconds"] for r in v]),
                            adapt_seconds=_stats([r.get("adapt_seconds", 0.0) for r in v]),
                            target_steps=sorted({int(r.get("target_steps", 0)) for r in v}))
                    for k, v in sorted(routes.items())})
        first = True
        for k, v in sorted(routes.items()):
            g = np.mean([r["gen_seconds"] for r in v])
            ad = np.mean([r.get("adapt_seconds", 0.0) for r in v])
            lead = (f"| {name} | {p['phi']:,} / {p['encoder']:,} / {p['transport']:,} | {arm['step']:,} | "
                    f"{tr['wall_seconds'] / 3600:.2f} |") if first else "| | | | |"
            md.append(f"{lead} {k} | {g:.2f} | {ad:.2f} |")
            first = False
    md += ["", out["timing_note"] + ".",
           "Auxiliary pretrained models: none in training; evaluation only: DINOv2-small (features, domain "
           "classifier) and CLIP ViT-B/32 (class probe, zero-shot).", note(a.dataset)]
    dst = ev / f"{a.tag}_cost.json"
    bc.write_json(dst, out)
    dst.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("hetero")
    s.add_argument("dataset")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--threads", type=int, default=2, help="torch CPU threads (BLAS is held at 1)")
    s = sub.add_parser("coordx")
    s.add_argument("dataset")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--repeats", type=int, default=4)
    s.add_argument("--device", default="cpu")
    s.add_argument("--threads", type=int, default=2, help="torch CPU threads (BLAS is held at 1)")
    s = sub.add_parser("curve")
    s.add_argument("dataset")
    s.add_argument("--models", nargs="+", required=True, help="N:CHECKPOINT_STEM, one per model")
    s.add_argument("--split", default="test")
    s.add_argument("--name", default="e4_coord_curve")
    s = sub.add_parser("msweep")
    s.add_argument("dataset")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--repeats", type=int, default=4)
    s.add_argument("--budgets", default="1,4,16,64")
    s.add_argument("--tag", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--smoke", action="store_true", help="16 samples, 10 DDIM steps; never reported")
    s = sub.add_parser("cost")
    s.add_argument("dataset")
    s.add_argument("--tag", required=True)
    a = ap.parse_args()
    {"hetero": cmd_hetero, "coordx": cmd_coordx, "msweep": cmd_msweep, "cost": cmd_cost,
     "curve": cmd_curve}[a.cmd](a)


if __name__ == "__main__":
    main()

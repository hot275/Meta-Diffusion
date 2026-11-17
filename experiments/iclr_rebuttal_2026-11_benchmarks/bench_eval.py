"""Benchmark evaluation: G1 gate, validation selection, the route matrix (E3/E4/E2), summaries.

Subcommands (run from any directory):

    instrument DATASET [--split test]
        build and cache the frozen scorer; prints its calibration on real target queries
    g1 DATASET --ckpt FILE [--split val|test]
        G1 semantic-capacity gate: decode the directly estimated target coordinate
        z_T = r(abundant target support: target_support_order + g1_extra) of every held-out
        (class, relation) with the Meta-Diff generator; requested-class top-1 against the
        real target queries' top-1 under the same frozen evaluator
    select DATASET --arm NAME=CKPT_STEM [--steps 30000,40000,50000] [--budgets]
        validation classes only: training length per arm (lowest mean feature-space SW of
        the arm's zero-target route), and the target-only refinement budget per K_T
    routes DATASET --arm meta=FILE --arm direct=FILE [--split test] [--repeats 4]
        the matched route matrix on identical episodes, seeds and sample counts; one npz
        of uint8 samples per (episode, arm); rows appended to a resumable jsonl
    summarise DATASET --tag TAG
        means and paired differences with class-cluster 95% bootstrap intervals

Every route of one episode shares the DDIM noise seed (bc.episode_seed), the refinement
stream (seed + 1) and the dropout stream (seed + 2). DDIM: 50 steps, eta = 0, 96 samples,
fp32. Paired differences: positive favours the reference route (default meta.transport).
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

N_SAMPLES, DDIM_STEPS = 96, 50
LOWER = ("pixel_sw", "pixel_mmd", "feat_sw", "feat_mmd")
HIGHER = ("class_top1", "class_top1_zeroshot", "target_share")
META_ROUTES0 = ("transport", "source_reuse", "wrong_source", "relation_only", "nn", "ridge", "kernel")
DIRECT_ROUTES0 = ("transport", "wrong_source", "relation_only")
BUDGET_GRID = [dict(steps=0, lr=0.01), dict(steps=25, lr=0.01), dict(steps=25, lr=0.03),
               dict(steps=100, lr=0.01), dict(steps=100, lr=0.03)]
FT_GRID = [dict(steps=50, lr_weights=1e-4), dict(steps=100, lr_weights=1e-4),
           dict(steps=100, lr_weights=3e-5), dict(steps=400, lr_weights=3e-5)]


# --------------------------------------------------------------------------------------
# model plumbing
# --------------------------------------------------------------------------------------

class Arm:
    """One trained checkpoint, rebuilt from its own stored config (EMA weights)."""

    def __init__(self, name: str, path: Path, device):
        import torch
        from posthoc_controls import load_checkpoint
        sd = torch.load(path, map_location="cpu", weights_only=False)
        self.bench = sd.get("bench")
        assert self.bench is not None, f"{path.name} is not a benchmark checkpoint"
        del sd
        self.model, self.enc, self.tr, self.cfg, self.step, used_ema = load_checkpoint(str(path), device)
        assert used_ema, f"{path.name}: no EMA weights"
        assert self.cfg.model.score_model == "film", "benchmark arms are FiLM models"
        self.name, self.path, self.kind = name, path, self.bench["arm"]
        assert name.split("_")[0] == self.kind, f"arm name {name} but checkpoint holds {self.kind}"
        self.device = device
        self.n_params = {"phi": sum(p.numel() for p in self.model.parameters()),
                         "encoder": sum(p.numel() for p in self.enc.parameters()),
                         "transport": sum(p.numel() for p in self.tr.parameters())}

    def rel(self, c: int):
        import torch
        return None if self.tr.relation_emb is None else torch.tensor([c], device=self.device)

    def transport(self, z_s, c: int):
        import torch
        with torch.no_grad():
            return self.tr(z_s.unsqueeze(0), self.rel(c)).squeeze(0)

    def generate(self, z, seed: int, n: int | None = None):
        import torch
        from diffusion.sampler import ddim_sample, make_eps_fn
        size = self.cfg.model.backbone_kwargs.get("image_size", 64)
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        with torch.no_grad():
            return ddim_sample(self.model.schedule, make_eps_fn(self.model, z),
                               (n or N_SAMPLES, 3, size, size), self.device, DDIM_STEPS, 0.0, g)


def resolve_ckpt(dataset: str, spec: str) -> Path:
    p = Path(spec)
    if not p.is_absolute():
        p = bc.WORK / dataset / "checkpoints" / (spec if spec.endswith(".pt") else spec + ".pt")
    assert p.exists(), p
    return p


def sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()


def batch_for(loader, src_ids, tgt_ids, c: int):
    import torch
    from episodes.officehome import OfficeBatch
    src = loader.fetch(src_ids)
    tgt = loader.fetch(tgt_ids) if tgt_ids else src[:0]
    return OfficeBatch(src, src, tgt, tgt, torch.tensor(c, device=loader.device, dtype=torch.long), {})


def save_samples(path: Path, arrays: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)


def safe(s: str) -> str:
    return s.replace(":", "__").replace("/", "_").replace(" ", "_")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def setup(dataset: str, split: str, device: str):
    import torch
    from bench_score import Scorer
    dev = torch.device(device)
    table = bc.load_table(dataset)
    scorer = Scorer(dataset, split, device, table=table)
    Loader = bc.make_loader_class()
    loader = Loader(table, split, dev, pools=scorer.pools).to_device()
    return dev, table, scorer, loader


# --------------------------------------------------------------------------------------
# instrument and G1
# --------------------------------------------------------------------------------------

def cmd_instrument(a) -> None:
    from bench_score import Scorer
    sc = Scorer(a.dataset, a.split, a.device, rebuild=a.rebuild)
    cal = {k: v for k, v in sc.meta["calibration"].items() if k != "per_class"}
    print(json.dumps({"probe_C": sc.meta["probe_C"], "probe_cv": sc.meta["probe_cv"], **cal}, indent=1))


def g1_support_ids(p: dict) -> list[str]:
    """G1's abundant target support for one (class, relation): target_support_order together
    with all of the frozen target_rest (g1_extra + evaluator halves), at least 21 images in
    every DomainNet cell (protocol, 2026-11-11). The evaluator half of
    target_rest also trains the class probe: G1 is a diagnostic, and the overlap is stated
    in its output."""
    return list(p["target_support_order"]) + list(p["g1_extra"]) + list(p["evaluator"])


def cmd_g1(a) -> None:
    import torch
    from bench_coord import encode_rows
    from bench_score import class_boot
    dev, table, scorer, loader = setup(a.dataset, a.split, a.device)
    ck = resolve_ckpt(a.dataset, a.ckpt)
    arm = Arm("meta", ck, dev)
    out = bc.WORK / a.dataset / "g1" / f"{a.split}_{ck.stem}.json"
    rows = []
    t_all = time.time()
    for ci, cls in enumerate(scorer.classes):
        for c, dom in enumerate(table.targets):
            p = scorer.pools["pools"][f"{a.split}:{cls}:{c}"]
            ids = g1_support_ids(p)
            z = encode_rows(arm.enc, loader, [table.id_to_row[s] for s in ids])
            # the source-only reference on the same seed, for the gap the gate is about
            src_ids = scorer.pools["pools"][f"{a.split}:{cls}"]["source_support_pool"]
            z_s = encode_rows(arm.enc, loader, [table.id_to_row[s] for s in src_ids])
            seed = bc.episode_seed(ci, c, 0)
            res = {}
            arrays = {}
            for route, zz in (("direct_target", z), ("transport_full_source", arm.transport(z_s, c))):
                sync(dev)
                t0 = time.perf_counter()
                x = bc.to_uint8(arm.generate(zz, seed))
                sync(dev)
                res[route] = dict(**scorer.score(x, cls, c), gen_seconds=time.perf_counter() - t0)
                arrays[route] = x
            save_samples(bc.WORK / a.dataset / "samples" / f"g1_{a.split}_{ck.stem}" / f"{safe(cls)}__{dom}.npz",
                         arrays, dict(class_name=cls, relation=c, target_domain=dom, seed=seed,
                                      n_target_support=len(ids), checkpoint=ck.name, step=arm.step))
            for route, m in res.items():
                rows.append(dict(class_name=cls, relation=c, target_domain=dom, route=route, seed=seed,
                                 n_target_support=len(ids), n_source=len(src_ids),
                                 **scorer.real_reference(cls, c), **m))
        print(f"G1 {a.split} {ci + 1}/{len(scorer.classes)} {cls}: " + ", ".join(
            f"{r['target_domain']}={r['class_top1']:.2f}/{r['real_class_top1']:.2f}" for r in rows[-2 * len(table.targets):]
            if r["route"] == "direct_target"), flush=True)
    summary = {}
    for dom in list(table.targets) + ["pooled"]:
        sel = [r for r in rows if dom == "pooled" or r["target_domain"] == dom]
        for route in ("direct_target", "transport_full_source"):
            for m in ("class_top1", "class_top1_zeroshot", "target_share", "feat_sw", "pixel_sw"):
                by = {}
                for r in sel:
                    if r["route"] == route:
                        by.setdefault(r["class_name"], []).append(r[m])
                summary[f"{dom}|{route}|{m}"] = class_boot(by)
        for m in ("real_class_top1", "real_class_top1_zeroshot", "real_target_share"):
            by = {}
            for r in sel:
                if r["route"] == "direct_target":
                    by.setdefault(r["class_name"], []).append(r[m])
            summary[f"{dom}|real|{m}"] = class_boot(by)
        by = {}
        for r in sel:
            if r["route"] == "direct_target":
                by.setdefault(r["class_name"], []).append(r["real_class_top1"] - r["class_top1"])
        summary[f"{dom}|real_minus_direct_target|class_top1"] = class_boot(by)
        # sensitivity: only cells whose abundant support has at least 30 images
        for m in ("class_top1", "target_share", "feat_sw"):
            by = {}
            for r in sel:
                if r["route"] == "direct_target" and r["n_target_support"] >= 30:
                    by.setdefault(r["class_name"], []).append(r[m])
            if by:
                summary[f"{dom}|direct_target_support_ge30|{m}"] = class_boot(by)
        by = {}
        for r in sel:
            if r["route"] == "direct_target" and r["n_target_support"] >= 30:
                by.setdefault(r["class_name"], []).append(r["real_class_top1"])
        if by:
            summary[f"{dom}|real_support_ge30|real_class_top1"] = class_boot(by)
    lines = [f"# G1 {a.dataset} {a.split}: {ck.name} (step {arm.step})", "",
             "Requested-class top-1 of samples decoded from z_T = r(target_support_order + target_rest), "
             "against the same frozen evaluator on the real target queries. n = target images in z_T.", "",
             "| class | relation | n | generated top-1 | real top-1 | target share | feat SW |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["route"] == "direct_target":
            lines.append(f"| {r['class_name']} | {r['target_domain']} | {r['n_target_support']} | "
                         f"{r['class_top1']:.3f} | {r['real_class_top1']:.3f} | {r['target_share']:.3f} | {r['feat_sw']:.4f} |")
    lines += ["", "| relation | cells | generated top-1 | real top-1 | generated top-1, n >= 30 | real top-1, n >= 30 |",
              "|---|---|---|---|---|---|"]
    for dom in list(table.targets) + ["pooled"]:
        f = lambda k: summary.get(k)
        cell = lambda k: "n/a" if f(k) is None else f"{f(k)['mean']:.3f} [{f(k)['lo']:.3f}, {f(k)['hi']:.3f}]"
        n_all = sum(1 for r in rows if r["route"] == "direct_target" and (dom == "pooled" or r["target_domain"] == dom))
        n_30 = sum(1 for r in rows if r["route"] == "direct_target" and r["n_target_support"] >= 30
                   and (dom == "pooled" or r["target_domain"] == dom))
        lines.append(f"| {dom} | {n_all} ({n_30} with n >= 30) | {cell(f'{dom}|direct_target|class_top1')} | "
                     f"{cell(f'{dom}|real|real_class_top1')} | {cell(f'{dom}|direct_target_support_ge30|class_top1')} | "
                     f"{cell(f'{dom}|real_support_ge30|real_class_top1')} |")
    lines += ["", f"Chance {1 / len(scorer.classes):.3f}. Intervals: class-cluster bootstrap, 10,000 resamples. "
              "The evaluator half of target_rest also trains the class probe (G1 is a diagnostic)."]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bc.write_json(out, dict(dataset=a.dataset, split=a.split, checkpoint=str(ck), step=arm.step,
                            n_samples=N_SAMPLES, ddim_steps=DDIM_STEPS,
                            support_rule="target_support_order + all target_rest",
                            overlap_note="the evaluator half of target_rest also trains the class probe",
                            chance_class=1.0 / len(scorer.classes),
                            evaluator=scorer.meta["calibration"] | {"per_class": None},
                            summary=summary, rows=rows, wall_seconds=time.time() - t_all))
    for dom in list(table.targets) + ["pooled"]:
        s = summary
        print(f"{dom:>10}: generated top-1 {s[f'{dom}|direct_target|class_top1']['mean']:.3f} "
              f"[{s[f'{dom}|direct_target|class_top1']['lo']:.3f}, {s[f'{dom}|direct_target|class_top1']['hi']:.3f}]"
              f"  real {s[f'{dom}|real|real_class_top1']['mean']:.3f}  chance {1 / len(scorer.classes):.3f}"
              f"  target share {s[f'{dom}|direct_target|target_share']['mean']:.3f}")
    print(f"wrote {out}")
    del torch


# --------------------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------------------

def run_episode(arm: Arm, ep: dict, partner: dict, loader, scorer, preds, budgets, k_eval,
                route_set: str, ft_budgets=None) -> tuple[list[dict], dict]:
    import torch
    from adaptation.budget import AdaptBudget
    from adaptation.coordinate import adapt
    dev = loader.device
    c, cls, seed = ep["relation"], ep["class_name"], ep["seed"]
    rows, arrays = [], {}
    b0 = batch_for(loader, ep["source_support_ids"], [], c)
    with torch.no_grad():
        z_s = arm.enc(b0.src_support)
        z_wrong_s = arm.enc(loader.fetch(partner["source_support_ids"]))
    zs = {}
    if arm.kind == "meta":
        names = META_ROUTES0 if route_set == "full" else ("transport", "nn", "ridge", "kernel")
    else:
        names = DIRECT_ROUTES0 if route_set == "full" else ("transport",)
    for r in names:
        if r == "transport":
            zs[r] = arm.transport(z_s, c)
        elif r == "source_reuse":
            zs[r] = z_s
        elif r == "wrong_source":
            zs[r] = arm.transport(z_wrong_s, c)
        elif r == "relation_only":
            zs[r] = arm.transport(torch.zeros_like(z_s), c)
        elif r in ("nn", "ridge", "kernel"):
            zp = preds.predict(r, z_s.detach().double().cpu().numpy(), c)[0]
            zs[r] = torch.as_tensor(zp, device=dev, dtype=z_s.dtype)
    common = dict(episode_id=ep["episode_id"], class_name=cls, class_index=ep["class_index"],
                  relation=c, target_domain=ep["target_domain"], repeat=ep["repeat"], seed=seed,
                  arm=arm.name, arm_kind=arm.kind, checkpoint=arm.path.name, step=arm.step)
    for r, z in zs.items():
        sync(dev)
        t0 = time.perf_counter()
        x = bc.to_uint8(arm.generate(z, seed))
        sync(dev)
        g = time.perf_counter() - t0
        arrays[r] = x
        rows.append(dict(common, route=r, K_T=0, target_steps=0, adapt_seconds=0.0, gen_seconds=g,
                         partner_class=partner["class_name"] if r == "wrong_source" else None,
                         **scorer.score(x, cls, c)))
    if arm.kind == "meta" and route_set == "full":
        for k in k_eval:
            b = batch_for(loader, ep["source_support_ids"], ep["target_support_order"][:k], c)
            todo = [("target_set_J0", "target_only", AdaptBudget(steps=0, lr=0.01, beta0=1.0, noise_batch=32))]
            if budgets:
                ch = budgets[str(k)]
                todo.append(("target_only", "target_only",
                             AdaptBudget(steps=int(ch["steps"]), lr=float(ch["lr"]), beta0=1.0, noise_batch=32)))
            if ft_budgets:
                ch = ft_budgets[str(k)]
                todo.append(("full_ft", "full_ft",
                             AdaptBudget(steps=int(ch["steps"]), lr_weights=float(ch["lr_weights"]), noise_batch=32)))
            for route, strat, bud in todo:
                torch.manual_seed(seed + 2)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(seed + 2)
                sync(dev)
                t0 = time.perf_counter()
                st = adapt(strat, arm.model, arm.enc, arm.tr, b, bud, arm.cfg.diffusion.loss_weighting,
                           generator=torch.Generator(device=dev).manual_seed(seed + 1))
                sync(dev)
                ta = time.perf_counter() - t0
                gm = st.model or arm.model
                t0 = time.perf_counter()
                with torch.no_grad():
                    from diffusion.sampler import ddim_sample, make_eps_fn
                    g = torch.Generator(device=dev).manual_seed(int(seed))
                    x = bc.to_uint8(ddim_sample(gm.schedule, make_eps_fn(gm, st.z), (N_SAMPLES, 3, 64, 64),
                                                dev, DDIM_STEPS, 0.0, g))
                sync(dev)
                arrays[f"{route}_K{k}"] = x
                rows.append(dict(common, route=route, K_T=k, target_steps=int(st.steps_taken),
                                 adapt_seconds=ta, gen_seconds=time.perf_counter() - t0,
                                 budget=dict(steps=bud.steps, lr=bud.lr, lr_weights=getattr(bud, "lr_weights", None)),
                                 **scorer.score(x, cls, c)))
                del st
    return rows, arrays


def episodes_with_partners(scorer, repeats, classes=None):
    eps = scorer.episodes(repeats)
    key = {(e["class_name"], e["relation"], e["repeat"]): e for e in eps}
    if classes:
        eps = [e for e in eps if e["class_name"] in classes]
    return [(e, key[(e["partner_class"], e["relation"], e["repeat"])]) for e in eps]


def cmd_routes(a) -> None:
    import torch
    from bench_coord import fit_predictors
    dev, table, scorer, loader = setup(a.dataset, a.split, a.device)
    arms = []
    for spec in a.arm:
        name, ck = spec.split("=", 1)
        arms.append(Arm(name, resolve_ckpt(a.dataset, ck), dev))
    budgets = json.loads(Path(a.budgets).read_text())["chosen"] if a.budgets else None
    ft_budgets = json.loads(Path(a.ft_budgets).read_text())["chosen"] if a.ft_budgets else None
    k_eval = tuple(bc.DATASETS.get(a.dataset, {}).get("k_eval", bc.PROTOCOL["k_eval"]))
    TrainLoader = bc.make_loader_class()
    preds = {}
    for arm in arms:
        if arm.kind == "meta":
            tl = TrainLoader(table, "train", dev, classes=arm.bench["train_classes"]).share_images_with(loader)
            preds[arm.name] = fit_predictors(arm.path, arm.enc, table, tl, arm.bench["train_classes"])
    tag = a.tag or f"{a.split}"
    rows_path = bc.WORK / a.dataset / "eval" / f"{tag}_rows.jsonl"
    done = {(r["episode_id"], r["arm"]) for r in read_rows(rows_path)}
    eps = episodes_with_partners(scorer, a.repeats, a.classes.split(",") if a.classes else None)
    # by repeat first (all class x relation cells of repeat 0, then repeat 1, ...), so that a run
    # stopped early leaves complete, balanced repeats (protocol, 14 Nov). Episodes
    # are independent (own seeds), so the order changes no number.
    eps.sort(key=lambda t: (t[0]["repeat"], t[0]["class_index"], t[0]["relation"]))
    if a.limit:
        eps = eps[: a.limit]
    # written before the loop, so that a run stopped early still has its configuration
    bc.write_json(bc.WORK / a.dataset / "eval" / f"{tag}_config.json",
                  dict(arms={x.name: dict(checkpoint=str(x.path), step=x.step, kind=x.kind,
                                          n_params=x.n_params, train_classes=len(x.bench["train_classes"]))
                             for x in arms},
                       repeats=a.repeats, split=a.split, route_set=a.route_set, budgets=budgets,
                       ft_budgets=ft_budgets, k_eval=k_eval, n_samples=N_SAMPLES, ddim_steps=DDIM_STEPS,
                       episode_order="repeat, class, relation"))
    t_all = time.time()
    for n, (ep, partner) in enumerate(eps):
        for arm in arms:
            if (ep["episode_id"], arm.name) in done:
                continue
            rows, arrays = run_episode(arm, ep, partner, loader, scorer, preds.get(arm.name),
                                       budgets if arm.kind == "meta" else None, k_eval, a.route_set,
                                       ft_budgets if arm.kind == "meta" else None)
            save_samples(bc.WORK / a.dataset / "samples" / tag / f"{safe(ep['episode_id'])}__{arm.name}.npz",
                         arrays, dict(episode=ep, arm=arm.name, checkpoint=arm.path.name, step=arm.step,
                                      routes=list(arrays), ddim_steps=DDIM_STEPS))
            for r in rows:
                append_row(rows_path, r)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        if (n + 1) % 10 == 0 or n + 1 == len(eps):
            print(f"{tag}: episode {n + 1}/{len(eps)} {ep['episode_id']} "
                  f"({(time.time() - t_all) / 60:.1f} min)", flush=True)
    summarise(a.dataset, tag)


def cmd_coord(a) -> None:
    """Coordinate-space errors on held-out episodes, beside the generation numbers.

    Reference: z_ref = r(target_support_order + g1_extra), the G1 abundant-support
    coordinate of (class, relation). Error: squared distance, in units of the mean
    between-class spread of z_ref within a relation (as E3a on CIFAR). Routes: the learned
    transport, the three predictors, relation-only, source reuse and the target-set
    encoding at each K_T. Paired against transport with class-cluster intervals.
    """
    import torch
    from bench_coord import encode_rows, fit_predictors
    from bench_score import class_boot
    dev, table, scorer, loader = setup(a.dataset, a.split, a.device)
    arm = Arm("meta", resolve_ckpt(a.dataset, a.ckpt), dev)
    TrainLoader = bc.make_loader_class()
    tl = TrainLoader(table, "train", dev, classes=arm.bench["train_classes"]).share_images_with(loader)
    preds = fit_predictors(arm.path, arm.enc, table, tl, arm.bench["train_classes"])
    k_eval = tuple(bc.DATASETS.get(a.dataset, {}).get("k_eval", bc.PROTOCOL["k_eval"]))
    zref = {}
    for cls in scorer.classes:
        for c in range(len(table.targets)):
            p = scorer.pools["pools"][f"{a.split}:{cls}:{c}"]
            ids = g1_support_ids(p)
            zref[(cls, c)] = encode_rows(arm.enc, loader, [table.id_to_row[s] for s in ids]).cpu().numpy()
    spread = {}
    for c in range(len(table.targets)):
        zs_ = np.stack([zref[(cls, c)] for cls in scorer.classes])
        d = ((zs_[:, None] - zs_[None]) ** 2).sum(-1)
        spread[c] = float(d[np.triu_indices(len(zs_), 1)].mean())
    unit = float(np.mean(list(spread.values())))
    rows = []
    for ep, _ in episodes_with_partners(scorer, a.repeats):
        c, cls = ep["relation"], ep["class_name"]
        with torch.no_grad():
            z_s = arm.enc(loader.fetch(ep["source_support_ids"]))
            zz = {"transport": arm.transport(z_s, c).cpu().numpy(), "source_reuse": z_s.cpu().numpy(),
                  "relation_only": arm.transport(torch.zeros_like(z_s), c).cpu().numpy()}
            for m in ("nn", "ridge", "kernel"):
                zz[m] = preds.predict(m, z_s.double().cpu().numpy(), c)[0]
            for k in k_eval:
                zz[f"target_set_K{k}"] = arm.enc(loader.fetch(ep["target_support_order"][:k])).cpu().numpy()
        for route, z in zz.items():
            rows.append(dict(episode_id=ep["episode_id"], class_name=cls, relation=c, route=route,
                             err=float(((z - zref[(cls, c)]) ** 2).sum() / unit)))
    key = {(r["episode_id"], r["route"]): r["err"] for r in rows}
    summary = {}
    for dom_i, dom in enumerate(list(table.targets) + ["pooled"]):
        sel = [r for r in rows if dom == "pooled" or r["relation"] == dom_i]
        for route in sorted({r["route"] for r in sel}):
            by, dby = {}, {}
            for r in sel:
                if r["route"] == route:
                    by.setdefault(r["class_name"], []).append(r["err"])
                    dby.setdefault(r["class_name"], []).append(r["err"] - key[(r["episode_id"], "transport")])
            summary[f"{dom}|{route}"] = class_boot(by)
            if route != "transport":
                summary[f"{dom}|{route}_minus_transport"] = class_boot(dby)
    out = bc.WORK / a.dataset / "coord" / f"error_{a.split}_{Path(arm.path).stem}.json"
    bc.write_json(out, dict(checkpoint=str(arm.path), step=arm.step, split=a.split, repeats=a.repeats,
                            unit_between_class_spread=unit, spread_by_relation=spread,
                            reference="r(target_support_order + target_rest), the G1 coordinate",
                            summary=summary, rows=rows))
    for k in sorted(summary):
        if k.startswith("pooled|"):
            s = summary[k]
            print(f"{k:45s} {s['mean']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]")
    print(f"wrote {out}")


# --------------------------------------------------------------------------------------
# validation selection
# --------------------------------------------------------------------------------------

def cmd_select(a) -> None:
    """Validation classes only. Training length: for each arm, the checkpoint among --steps
    with the lowest mean feature-space SW of its zero-target route (meta: transport;
    direct: its conditioning route). Budgets: target-only refinement (J, lr) per K_T by
    the lowest mean feature-space SW, on the selected meta checkpoint."""
    import torch
    from adaptation.budget import AdaptBudget
    from adaptation.coordinate import adapt
    dev, table, scorer, loader = setup(a.dataset, "val", a.device)
    eps = episodes_with_partners(scorer, a.repeats)
    if a.limit:
        eps = eps[: a.limit]
    out_path = bc.WORK / a.dataset / "select" / f"{a.tag}.json"
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for spec in a.arm:
        name, stem = spec.split("=", 1)
        steps = [int(s) for s in a.steps.split(",")]
        res.setdefault(name, {})
        for s in steps:
            if str(s) in res[name]:
                continue
            arm = Arm(name, resolve_ckpt(a.dataset, f"{stem}_step{s}"), dev)
            vals = {"feat_sw": [], "pixel_sw": [], "class_top1": [], "target_share": []}
            for ep, _ in eps:
                with torch.no_grad():
                    z_s = arm.enc(loader.fetch(ep["source_support_ids"]))
                x = bc.to_uint8(arm.generate(arm.transport(z_s, ep["relation"]), ep["seed"]))
                m = scorer.score(x, ep["class_name"], ep["relation"])
                for k in vals:
                    vals[k].append(m[k])
            res[name][str(s)] = {k: float(np.mean(v)) for k, v in vals.items()}
            print(f"select {name} step {s}: {res[name][str(s)]}", flush=True)
            bc.write_json(out_path, res)
        res[name]["chosen_step"] = int(min(steps, key=lambda s: res[name][str(s)]["feat_sw"]))
        bc.write_json(out_path, res)
    if a.budgets:
        name, stem = a.budgets.split("=", 1)
        arm = Arm(name, resolve_ckpt(a.dataset, stem), dev)
        k_eval = tuple(bc.DATASETS.get(a.dataset, {}).get("k_eval", bc.PROTOCOL["k_eval"]))
        table_b = {}
        for k in k_eval:
            for gi, g in enumerate(BUDGET_GRID):
                vals = []
                for ep, _ in eps:
                    b = batch_for(loader, ep["source_support_ids"], ep["target_support_order"][:k], ep["relation"])
                    bud = AdaptBudget(steps=g["steps"], lr=g["lr"], beta0=1.0, noise_batch=32)
                    st = adapt("target_only", arm.model, arm.enc, arm.tr, b, bud, arm.cfg.diffusion.loss_weighting,
                               generator=torch.Generator(device=dev).manual_seed(ep["seed"] + 1))
                    x = bc.to_uint8(arm.generate(st.z, ep["seed"]))
                    vals.append(scorer.score(x, ep["class_name"], ep["relation"])["feat_sw"])
                table_b[f"{k}|{gi}"] = float(np.mean(vals))
                print(f"budget K={k} {g}: feat_sw {table_b[f'{k}|{gi}']:.4f}", flush=True)
        chosen = {str(k): BUDGET_GRID[min(range(len(BUDGET_GRID)), key=lambda i: table_b[f"{k}|{i}"])]
                  for k in k_eval}
        bc.write_json(bc.WORK / a.dataset / "select" / f"{a.tag}_target_only_budgets.json",
                      dict(checkpoint=stem, grid=BUDGET_GRID, table=table_b, chosen=chosen,
                           rule="lowest mean validation feature-space SW", repeats=a.repeats))
        print(json.dumps(chosen))
    if a.ft_budgets:
        # E2: full fine-tuning of every generator weight from K_T target images (z fixed at 0)
        name, stem = a.ft_budgets.split("=", 1)
        arm = Arm(name, resolve_ckpt(a.dataset, stem), dev)
        k_eval = tuple(bc.DATASETS.get(a.dataset, {}).get("k_eval", bc.PROTOCOL["k_eval"]))
        table_f = {}
        for k in k_eval:
            for gi, g in enumerate(FT_GRID):
                vals = []
                for ep, _ in eps:
                    b = batch_for(loader, ep["source_support_ids"], ep["target_support_order"][:k], ep["relation"])
                    bud = AdaptBudget(steps=g["steps"], lr_weights=g["lr_weights"], noise_batch=32)
                    torch.manual_seed(ep["seed"] + 2)
                    if dev.type == "cuda":
                        torch.cuda.manual_seed_all(ep["seed"] + 2)
                    st = adapt("full_ft", arm.model, arm.enc, arm.tr, b, bud, arm.cfg.diffusion.loss_weighting,
                               generator=torch.Generator(device=dev).manual_seed(ep["seed"] + 1))
                    from diffusion.sampler import ddim_sample, make_eps_fn
                    with torch.no_grad():
                        gg = torch.Generator(device=dev).manual_seed(int(ep["seed"]))
                        x = bc.to_uint8(ddim_sample(st.model.schedule, make_eps_fn(st.model, st.z),
                                                    (N_SAMPLES, 3, 64, 64), dev, DDIM_STEPS, 0.0, gg))
                    vals.append(scorer.score(x, ep["class_name"], ep["relation"])["feat_sw"])
                    del st
                table_f[f"{k}|{gi}"] = float(np.mean(vals))
                print(f"full FT K={k} {g}: feat_sw {table_f[f'{k}|{gi}']:.4f}", flush=True)
        chosen = {str(k): FT_GRID[min(range(len(FT_GRID)), key=lambda i: table_f[f"{k}|{i}"])] for k in k_eval}
        bc.write_json(bc.WORK / a.dataset / "select" / f"{a.tag}_full_ft_budgets.json",
                      dict(checkpoint=stem, grid=FT_GRID, table=table_f, chosen=chosen,
                           rule="lowest mean validation feature-space SW", repeats=a.repeats))
        print(json.dumps(chosen))


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------

def complete_repeats(dataset: str, rows: list[dict], split: str = "test") -> int:
    """Number of leading repeats (0, 1, ...) in which every class x relation episode has rows
    from every arm present in the rows."""
    pools = json.loads((bc.WORK / dataset / "pools.json").read_text(encoding="utf-8"))
    cells = {tuple(k.split(":")[1:]) for k in pools["pools"] if k.startswith(f"{split}:") and k.count(":") == 2}
    arms = {r["arm"] for r in rows}
    have = {(r["repeat"], r["arm"], r["class_name"], str(r["relation"])) for r in rows}
    n = 0
    while arms and all((n, arm, c, rel) in have for arm in arms for c, rel in cells):
        n += 1
    return n


def summarise(dataset: str, tag: str, ref=("meta", "transport", 0), repeats_done: int | None = None) -> dict:
    from bench_score import class_boot
    rows = read_rows(bc.WORK / dataset / "eval" / f"{tag}_rows.jsonl")
    if repeats_done is not None:
        # a run stopped early (16 Nov 06:00 rule, fixed before any result): complete repeats only
        n_ok = complete_repeats(dataset, rows)
        assert repeats_done <= n_ok, f"only {n_ok} complete repeats, {repeats_done} requested"
        rows = [r for r in rows if r["repeat"] < repeats_done]
    key = {(r["episode_id"], r["arm"], r["route"], r["K_T"]): r for r in rows}
    metrics = LOWER + HIGHER
    doms = sorted({r["target_domain"] for r in rows})
    out = {"note": "paired: positive favours the reference route; intervals: class-cluster bootstrap, "
                   "10,000 resamples, seed 20261020", "reference": list(ref), "means": {}, "paired": {},
           "classwise": {}, "cost": {},
           "repeats_used": sorted({int(r["repeat"]) for r in rows}),
           "stopped_early": None if repeats_done is None else (
               f"stopped after {repeats_done} complete repeats (deviation; rule fixed 14 Nov before any "
               "result: stop at the last complete repeat if all repeats cannot finish by 16 Nov 06:00 UTC)")}
    combos = sorted({(r["arm"], r["route"], r["K_T"]) for r in rows})
    for dom in doms + ["pooled"]:
        sel = [r for r in rows if dom == "pooled" or r["target_domain"] == dom]
        for arm, route, k in combos:
            sub = [r for r in sel if (r["arm"], r["route"], r["K_T"]) == (arm, route, k)]
            if not sub:
                continue
            for m in metrics:
                by = {}
                for r in sub:
                    by.setdefault(r["class_name"], []).append(r[m])
                out["means"][f"{dom}|{arm}.{route}|K={k}|{m}"] = class_boot(by)
            refs = [(arm, route, k, ref)]
            # within-arm controls against that arm's own transport
            if (arm, route) != (ref[0], ref[1]) and route != "transport":
                refs.append((arm, route, k, (arm, "transport", 0)))
            for _, _, _, rr in refs:
                if (arm, route, k) == tuple(rr):
                    continue
                for m in metrics:
                    by = {}
                    for r in sub:
                        o = key.get((r["episode_id"], rr[0], rr[1], rr[2]))
                        if o is None:
                            continue
                        d = r[m] - o[m] if m in LOWER else o[m] - r[m]
                        by.setdefault(r["class_name"], []).append(d)
                    if by:
                        out["paired"][f"{dom}|{arm}.{route}|K={k} vs {rr[0]}.{rr[1]}|K={rr[2]}|{m}"] = class_boot(by)
    for arm, route, k in combos:
        for r in rows:
            if (r["arm"], r["route"], r["K_T"]) == (arm, route, k):
                cell = out["classwise"].setdefault(f"{arm}.{route}|K={k}", {}).setdefault(
                    f"{r['class_name']}|{r['target_domain']}", {m: [] for m in metrics})
                for m in metrics:
                    cell[m].append(r[m])
        sub = [r for r in rows if (r["arm"], r["route"], r["K_T"]) == (arm, route, k)]
        out["cost"][f"{arm}.{route}|K={k}"] = dict(
            gen_seconds=float(np.mean([r["gen_seconds"] for r in sub])),
            adapt_seconds=float(np.mean([r["adapt_seconds"] for r in sub])),
            target_steps=float(np.mean([r["target_steps"] for r in sub])), n_rows=len(sub))
    for name, cells in out["classwise"].items():
        for cell, d in cells.items():
            cells[cell] = {m: float(np.mean(v)) for m, v in d.items()}
    bc.write_json(bc.WORK / dataset / "eval" / f"{tag}_summary.json", out)
    lines = [f"# {dataset} {tag}: means (class-cluster 95% intervals)", "",
             f"Repeats used: {out['repeats_used']}." + (f" {out['stopped_early']}." if out["stopped_early"] else ""), "",
             "| relation | arm.route | K_T | feat_sw | pixel_sw | class_top1 | target_share |", "|---|---|---|---|---|---|---|"]
    for dom in doms + ["pooled"]:
        for arm, route, k in combos:
            g = lambda m: out["means"].get(f"{dom}|{arm}.{route}|K={k}|{m}")
            if g("feat_sw") is None:
                continue
            cells = " | ".join(f"{g(m)['mean']:.4f} [{g(m)['lo']:.4f}, {g(m)['hi']:.4f}]"
                               for m in ("feat_sw", "pixel_sw", "class_top1", "target_share"))
            lines.append(f"| {dom} | {arm}.{route} | {k} | {cells} |")
    lines += ["", f"## Paired differences against {ref[0]}.{ref[1]} (positive favours it)", "",
              "| relation | comparison | feat_sw | pixel_sw | class_top1 |", "|---|---|---|---|---|"]
    for name in sorted(out["paired"]):
        if not name.endswith("|feat_sw") or f" vs {ref[0]}.{ref[1]}|K={ref[2]}" not in name:
            continue
        stem = name[: -len("|feat_sw")]
        dom, comp = stem.split("|", 1)
        cells = " | ".join(
            "{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]".format(**out["paired"][f"{stem}|{m}"])
            for m in ("feat_sw", "pixel_sw", "class_top1"))
        lines.append(f"| {dom} | {comp} | {cells} |")
    (bc.WORK / dataset / "eval").mkdir(parents=True, exist_ok=True)
    (bc.WORK / dataset / "eval" / f"{tag}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("instrument")
    p.add_argument("dataset")
    p.add_argument("--split", default="test")
    p.add_argument("--rebuild", action="store_true")
    p = sub.add_parser("g1")
    p.add_argument("dataset")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val")
    p = sub.add_parser("select")
    p.add_argument("dataset")
    p.add_argument("--arm", action="append", default=[], help="NAME=checkpoint stem without _stepN")
    p.add_argument("--steps", default="30000,40000,50000")
    p.add_argument("--budgets", default="", help="NAME=checkpoint file: select target-only budgets")
    p.add_argument("--ft-budgets", default="", help="NAME=checkpoint file: select full fine-tuning budgets")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="smoke tests: first N episodes")
    p.add_argument("--tag", default="val_select")
    p = sub.add_parser("routes")
    p.add_argument("dataset")
    p.add_argument("--arm", action="append", required=True, help="NAME=checkpoint file")
    p.add_argument("--split", default="test")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--budgets", default="")
    p.add_argument("--ft-budgets", default="")
    p.add_argument("--route-set", choices=("full", "e4"), default="full")
    p.add_argument("--classes", default="")
    p.add_argument("--limit", type=int, default=0, help="smoke tests: first N episodes")
    p.add_argument("--tag", default="")
    p = sub.add_parser("summarise")
    p.add_argument("dataset")
    p.add_argument("--tag", required=True)
    p.add_argument("--repeats-done", type=int, default=None, help="use only the first N complete repeats (a run stopped early)")
    p = sub.add_parser("coord")
    p.add_argument("dataset")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--repeats", type=int, default=4)
    for s in sub.choices.values():
        s.add_argument("--device", default="cuda")
        s.add_argument("--smoke", action="store_true", help="16 samples, 10 DDIM steps; never reported")
    a = ap.parse_args()
    if getattr(a, "smoke", False):
        global N_SAMPLES, DDIM_STEPS
        N_SAMPLES, DDIM_STEPS = 16, 10
        BUDGET_GRID[:] = [dict(steps=0, lr=0.01), dict(steps=3, lr=0.01)]
        FT_GRID[:] = [dict(steps=3, lr_weights=1e-4), dict(steps=5, lr_weights=3e-5)]
        if hasattr(a, "tag"):
            a.tag = (a.tag or "smoke") + ("" if "smoke" in (a.tag or "smoke") else "_smoke")
    if a.cmd == "summarise":
        summarise(a.dataset, a.tag, repeats_done=a.repeats_done)
        return
    {"instrument": cmd_instrument, "g1": cmd_g1, "select": cmd_select, "routes": cmd_routes,
     "coord": cmd_coord}[a.cmd](a)


if __name__ == "__main__":
    main()

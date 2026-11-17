"""ICLR 2027 rebuttal, E1/E2 evaluation: new arms against the headline checkpoint.

All arms are scored on exactly the regenerated A9 test episodes of Table 1B, built by
experiments/additional_cifar_controls/run_additional_cifar.py in its B1/B3 mode:
20 held-out classes x 3 corruptions x K_T in {1, 5, 20}. Each route draws 96 DDIM-50
samples and is compared with 128 target queries. Every route of episode i shares the
generation seed 4321 + 100 i, the refinement stream seed + 1 and the dropout seed + 2.

Routes
    headline  transport, wrong_source, relation_only, target_only (stored budget, J = 25)
    direct    transport, wrong_source, relation_only
    notgt     transport, wrong_source, relation_only
    fsdm      target_set_J0 (amortised r(D_T), no refinement), target_set_J25
    headline  nn_transfer, ridge_transfer, kernel_transfer (N1): the target coordinate
              predicted from z_S by coord_transfer.py, fitted on training classes only,
              decoded by the headline generator with no refinement
    meta_s<S>, direct_s<S>  transport, wrong_source, relation_only (N2): the same two
              objectives retrained at extra training seeds S (--seeds)
    tfree, tfree_notgt  transport, wrong_source, relation_only (A1, --tfree): the
              transport-free (z_S, c) control of tfree_arm.py. Here `transport` names the
              zero-target route of that arm: z_S unchanged plus the relation token c, with no
              coordinate map; `wrong_source` swaps z_S as usual; `relation_only` is z = 0
              with the token c.
    tfree_s<S>  the same three routes for tfree retrained at extra seed S (--tfree-seeds),
              paired with meta_s<S>.
Metrics: pixel SW (256 projections, seed 0), energy MMD (64 / 64), DINO-100 requested-class
fraction, and the 20-way CNN class consistency trained on the test classes' real images.
Intervals: paired class-cluster bootstrap, 10,000 resamples, seed 20261020.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REV = REPO / "experiments" / "additional_cifar_controls"
ROUTES = {
    # target_set_J0 on the headline model tests E3a's coordinate crossover with the generator
    # held fixed: transport versus the amortised encoding of K_T target images, no refinement
    "headline": ("transport", "wrong_source", "relation_only", "target_only", "target_set_J0",
                 "nn_transfer", "ridge_transfer", "kernel_transfer"),
    "direct": ("transport", "wrong_source", "relation_only"),
    "notgt": ("transport", "wrong_source", "relation_only"),
    "fsdm": ("target_set_J0", "target_set_J25"),
    "tfree": ("transport", "wrong_source", "relation_only"),          # A1
    "tfree_notgt": ("transport", "wrong_source", "relation_only"),    # A1
}
TRANSFER = {"nn_transfer": "nn", "ridge_transfer": "ridge", "kernel_transfer": "kernel"}
SEED_ROUTES = ("transport", "wrong_source", "relation_only")
HEADLINE_SEED = 12345


FILM = {  # N3: the paper's FiLM run (a8) and its direct-conditioning counterpart
    "film_meta": REPO / "checkpoints" / "a8_film_linear_step50000.pt",
    "film_direct": HERE / "work" / "checkpoints" / "rebuttal_film_direct_step50000.pt",
}


def routes_for(arm: str) -> tuple:
    if arm in ROUTES:
        return ROUTES[arm]
    assert arm.startswith(("meta_s", "direct_s", "film_", "tfree_s")), arm
    return SEED_ROUTES
LOWER_BETTER = ("sw", "mmd")
HIGHER_BETTER = ("dino", "cnn")


def load_b():
    spec = importlib.util.spec_from_file_location("b_exp", REV / "run_additional_cifar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def partners(eps: list[dict]) -> dict[int, int]:
    """Wrong source: the next distinct class within the same corruption and K, cyclic."""
    out = {}
    for i, e in enumerate(eps):
        same = [j for j, f in enumerate(eps) if f["cor"] == e["cor"] and f["k"] == e["k"]]
        pos = same.index(i)
        for step in range(1, len(same)):
            j = same[(pos + step) % len(same)]
            if eps[j]["fid"] != e["fid"]:
                out[i] = j
                break
    assert len(out) == len(eps)
    return out


def lock_rows(rows_path: Path):
    """Exclusive lock on the rows file for the life of this process. A second evaluation
    waits instead of appending concurrently. The OS releases the lock if a process dies."""
    import os
    import time
    f = open(rows_path.with_suffix(".lock"), "a+")
    if os.name == "nt":
        import msvcrt
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                return f
            except OSError:
                print(f"waiting for another evaluation to release {rows_path.name}", flush=True)
                time.sleep(60)
    import fcntl
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def evaluate(a) -> None:
    b = load_b()
    import torch
    from evaluation.instruments import train_class_instrument

    dev = torch.device(a.device)
    b.DEVICE = dev                                   # Dino and setup read the module global
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows_path = work / f"eval_rows{a.tag}.jsonl"
    _lock = lock_rows(rows_path)                     # held until the process exits

    head_model, head_enc, head_tr, head_cfg, split, loader = b.setup("test")
    assert b.digest(b.CKPT).startswith("be2b86b158cf"), "headline checkpoint changed"
    arms = {"headline": (head_model, head_enc, head_tr, head_cfg)}
    for arm in ("direct", "notgt", "fsdm"):
        path = work / "checkpoints" / a.ckpt_template.format(run=f"rebuttal_{arm}")
        if not path.exists():
            print(f"skip {arm}: {path.name} not found")
            continue
        m, e, t, c, step, used_ema = b.load_checkpoint(str(path), dev)
        assert used_ema, f"{arm}: no EMA weights in checkpoint"
        arms[arm] = (m, e, t, c)
        print(f"loaded {arm} step {step}")
    for s in a.seeds:                                # N2: extra training seeds
        assert s != HEADLINE_SEED, "seed 12345 is the headline and the plain direct arm"
        for obj in ("meta", "direct"):
            path = work / "checkpoints" / a.ckpt_template.format(run=f"rebuttal_{obj}_seed{s}")
            if not path.exists():
                print(f"skip {obj}_s{s}: {path.name} not found")
                continue
            m, e, t, c, step, used_ema = b.load_checkpoint(str(path), dev)
            assert used_ema and step == 50000, f"{obj}_s{s}: step {step}, ema {used_ema}"
            # load_checkpoint rebuilds only the config sections that define the model; its
            # top-level fields (global_seed, run_name) are defaults. Read the stored config.
            stored = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["config"]
            assert stored["global_seed"] == s, f"{obj}_s{s}: checkpoint records seed {stored['global_seed']}"
            assert stored["run_name"] == f"rebuttal_{obj}_seed{s}", stored["run_name"]
            arms[f"{obj}_s{s}"] = (m, e, t, c)
            print(f"loaded {obj}_s{s} step {step}")
    if a.film:                                       # N3
        for arm, path in FILM.items():
            if not path.exists():
                print(f"skip {arm}: {path.name} not found")
                continue
            m, e, t, c, step, used_ema = b.load_checkpoint(str(path), dev)
            assert used_ema and step == 50000, f"{arm}: step {step}, ema {used_ema}"
            assert c.model.score_model == "film", f"{arm}: built as {c.model.score_model}"
            assert type(m).__name__ == "FiLMScoreModel", f"{arm}: loaded {type(m).__name__}"
            arms[arm] = (m, e, t, c)
            print(f"loaded {arm} step {step}")
    if a.tfree:                                      # A1: the transport-free (z_S, c) control
        from tfree_arm import TFREE_ARMS, load_for_eval
        for arm in TFREE_ARMS:
            path = work / "checkpoints" / a.ckpt_template.format(run=f"rebuttal_{arm}")
            if not path.exists():
                print(f"skip {arm}: {path.name} not found")
                continue
            m, e, t, c, step, used_ema = load_for_eval(path, dev, b.load_checkpoint)
            stored = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            assert used_ema, f"{arm}: no EMA weights in checkpoint"
            assert stored["rebuttal_arm"] == arm, f"{arm}: checkpoint holds {stored['rebuttal_arm']}"
            assert stored["config"]["global_seed"] == HEADLINE_SEED, stored["config"]["global_seed"]
            arms[arm] = (m, e, t, c)
            print(f"loaded {arm} step {step}")
        for s in a.tfree_seeds:                      # A1 extra seeds, paired with meta_s<S>
            assert s != HEADLINE_SEED, "seed 12345 is the plain tfree arm"
            path = work / "checkpoints" / a.ckpt_template.format(run=f"rebuttal_tfree_seed{s}")
            if not path.exists():
                print(f"skip tfree_s{s}: {path.name} not found")
                continue
            m, e, t, c, step, used_ema = load_for_eval(path, dev, b.load_checkpoint)
            stored = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            assert used_ema, f"tfree_s{s}: no EMA weights in checkpoint"
            assert stored["rebuttal_arm"] == "tfree", stored["rebuttal_arm"]
            assert stored["config"]["global_seed"] == s, stored["config"]["global_seed"]
            assert stored["config"]["run_name"] == f"rebuttal_tfree_seed{s}", stored["config"]["run_name"]
            arms[f"tfree_s{s}"] = (m, e, t, c)
            print(f"loaded tfree_s{s} step {step}")
    predictors = None
    if not a.skip_transfer:                          # N1: fitted by coord_transfer.py fit
        from coord_transfer import Predictors
        from episodes.domainshift import CORRUPTION_ID
        predictors = Predictors()

    eps = b.episodes(loader, split, "test")
    for i, e in enumerate(eps):
        e["index"] = i                               # the A9/B1_B3 episode index and seed
    part_full = partners(eps)
    if a.limit_classes:                              # smoke tests: a subset keeping >= 2 classes
        keep = sorted({e["fid"] for e in eps})[: a.limit_classes]
        eps = [e for e in eps if e["fid"] in keep and (not a.only_k or e["k"] == a.only_k)
               and (not a.only_cor or e["cor"] == a.only_cor)]
    part = {n: next(m for m, f in enumerate(eps) if f["fid"] != e["fid"] and f["cor"] == e["cor"]
                    and f["k"] == e["k"]) for n, e in enumerate(eps)} if a.limit_classes else part_full
    dino = b.Dino(loader, split)
    raw = b.load_cifar100()
    cnn, cnn_meta = train_class_instrument(raw, split, "test", dev, seed=b.SEED,
                                           epochs=a.instrument_epochs)
    cnn.eval()
    calib = {"cnn_fine_ceiling": float(np.mean(list(cnn_meta["acc_fine"].values()))),
             "cnn_chance": 1.0 / cnn_meta["n_fine"]}
    (work / f"instrument{a.tag}.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")

    @torch.no_grad()
    def cnn_score(x, fid):
        pred = cnn(x.to(dev)).argmax(1)
        return float((pred == cnn_meta["fine_to_row"][fid]).float().mean())

    done = {(r["episode"], r["arm"], r["route"]) for r in read_rows(rows_path)}
    for n, ep in enumerate(eps):
        i = ep["index"]
        seed = b.SEED + 100 * i
        real = ep["batch"].tgt_query
        real_dino = dino.score(real, ep["fid"])["semantic_fraction"]
        real_cnn = cnn_score(real, ep["fid"])
        for arm, (model, enc, tr, cfg) in arms.items():
            budget = b.AdaptBudget(steps=cfg.adapt.steps, lr=cfg.adapt.lr,
                                   beta0=cfg.adapt.beta0, noise_batch=cfg.adapt.noise_batch)
            for route in routes_for(arm):
                if (i, arm, route) in done:
                    continue
                if route in TRANSFER and predictors is None:
                    continue
                torch.manual_seed(seed + 2)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(seed + 2)
                gen = torch.Generator(device=dev).manual_seed(seed + 1)
                override, strat, bud = None, None, budget
                if route in TRANSFER:
                    batch = ep["batch"]
                    assert int(batch.relation.reshape(-1)[0]) == CORRUPTION_ID[ep["cor"]], ep["cor"]
                    with torch.no_grad():
                        z_s = enc(batch.src_support).float().cpu().numpy()
                    z = torch.as_tensor(predictors.predict(TRANSFER[route], z_s, ep["cor"])[0],
                                        dtype=torch.float32, device=dev)
                    x = b.generate(model, z, a.n_samples, seed, 50, dev)
                    mm = b.metrics(x, real)
                    row = dict(episode=i, arm=arm, route=route, fid=ep["fid"], cor=ep["cor"],
                               k=ep["k"], seed=seed, steps_taken=0, partner_fid=None,
                               sw=mm["sw"], mmd=mm["mmd"],
                               dino=dino.score(x, ep["fid"])["semantic_fraction"],
                               cnn=cnn_score(x, ep["fid"]), real_dino=real_dino,
                               real_cnn=real_cnn, n_generated=a.n_samples, n_query=len(real))
                    with rows_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    continue
                if route == "transport":
                    strat = "transport_no_refine"
                elif route == "wrong_source":
                    strat = "transport_no_refine"
                    with torch.no_grad():
                        override = enc(eps[part[n]]["batch"].src_support)
                elif route == "relation_only":
                    strat = "relation_only"
                elif route in ("target_only", "target_set_J25"):
                    strat = "target_only"
                elif route == "target_set_J0":
                    strat, bud = "target_only", budget.replace(steps=0)
                st = b.adapt(strat, model, enc, tr, ep["batch"], bud,
                             cfg.diffusion.loss_weighting, z_s_override=override, generator=gen)
                x = b.generate(model, st.z, a.n_samples, seed, 50, dev)
                mm = b.metrics(x, real)
                row = dict(episode=i, arm=arm, route=route, fid=ep["fid"], cor=ep["cor"],
                           k=ep["k"], seed=seed, steps_taken=st.steps_taken,
                           partner_fid=eps[part[n]]["fid"] if route == "wrong_source" else None,
                           sw=mm["sw"], mmd=mm["mmd"],
                           dino=dino.score(x, ep["fid"])["semantic_fraction"],
                           cnn=cnn_score(x, ep["fid"]), real_dino=real_dino, real_cnn=real_cnn,
                           n_generated=a.n_samples, n_query=len(real))
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        print(f"episode {n + 1}/{len(eps)} (index {i}) class={ep['fid']} {ep['cor']} K={ep['k']}",
              flush=True)
    summarise(rows_path, work, a.tag)


def class_boot(diff_by_class: dict, idx: np.ndarray) -> dict:
    fids = sorted(diff_by_class)
    vals = np.array([np.mean(diff_by_class[f]) for f in fids])
    boots = vals[idx[:, : len(vals)] % len(vals)].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean=float(vals.mean()), lo=float(lo), hi=float(hi),
                resolved=bool(lo > 0 or hi < 0), n_classes=len(vals))


def summarise(rows_path: Path, work: Path, tag: str = "") -> dict:
    rows = read_rows(rows_path)
    key = {(r["episode"], r["arm"], r["route"]): r for r in rows}
    n_cls = len({r["fid"] for r in rows})
    idx = np.random.default_rng(20261020).integers(0, n_cls, size=(10000, n_cls))
    main = ("headline", "transport")
    comparisons = [
        ("direct", "transport", main), ("notgt", "transport", main),
        ("fsdm", "target_set_J0", main), ("fsdm", "target_set_J25", main),
        ("headline", "target_only", main), ("headline", "target_set_J0", main),
        ("headline", "wrong_source", main),
        ("headline", "relation_only", main),
        ("direct", "wrong_source", ("direct", "transport")),
        ("direct", "relation_only", ("direct", "transport")),
        ("notgt", "wrong_source", ("notgt", "transport")),
        ("notgt", "relation_only", ("notgt", "transport")),
        ("fsdm", "target_set_J0", ("headline", "target_only")),
    ]
    comparisons += [("headline", route, main) for route in TRANSFER]           # N1
    seeds = sorted({int(r["arm"].split("_s")[1]) for r in rows
                    if r["arm"].startswith(("meta_s", "direct_s"))})
    for s in seeds:                                                            # N2
        ref = (f"meta_s{s}", "transport")
        comparisons += [(f"direct_s{s}", "transport", ref),
                        (f"meta_s{s}", "wrong_source", ref), (f"meta_s{s}", "relation_only", ref),
                        (f"direct_s{s}", "wrong_source", (f"direct_s{s}", "transport")),
                        (f"direct_s{s}", "relation_only", (f"direct_s{s}", "transport"))]
    if any(r["arm"].startswith("film_") for r in rows):                       # N3
        fm = ("film_meta", "transport")
        comparisons += [("film_direct", "transport", fm), ("film_meta", "transport", main),
                        ("film_meta", "wrong_source", fm), ("film_meta", "relation_only", fm),
                        ("film_direct", "wrong_source", ("film_direct", "transport")),
                        ("film_direct", "relation_only", ("film_direct", "transport"))]
    if any(r["arm"].startswith("tfree") for r in rows):                       # A1
        comparisons += [("tfree", "transport", main),
                        ("tfree", "transport", ("direct", "transport")),
                        ("tfree", "transport", ("notgt", "transport")),
                        ("tfree_notgt", "transport", ("notgt", "transport")),
                        ("tfree_notgt", "transport", main),
                        ("tfree_notgt", "transport", ("tfree", "transport"))]
        for arm in ("tfree", "tfree_notgt"):
            comparisons += [(arm, "wrong_source", (arm, "transport")),
                            (arm, "relation_only", (arm, "transport"))]
    tseeds = sorted({int(r["arm"][len("tfree_s"):]) for r in rows if r["arm"].startswith("tfree_s")})
    for s in tseeds:                                                           # A1 seeds
        comparisons += [(f"tfree_s{s}", "transport", (f"meta_s{s}", "transport")),
                        (f"tfree_s{s}", "wrong_source", (f"tfree_s{s}", "transport")),
                        (f"tfree_s{s}", "relation_only", (f"tfree_s{s}", "transport"))]
    out = {"means": {}, "paired": {}, "note": "paired effects: positive favours the reference route",
           "note_cnn": ("the CNN identity instrument is retrained, not bit-exactly, in every "
                        "evaluation run; a cnn comparison is reported only when both sides were "
                        "scored by the same run (equal real_cnn on every paired episode). Those "
                        "withheld are listed in cnn_cross_instrument. cnn means are comparable "
                        "only within one run."),
           "cnn_cross_instrument": []}
    for slice_k in (1, 5, 20, "pooled"):
        sel = [r for r in rows if slice_k == "pooled" or r["k"] == slice_k]
        for arm, route in {(r["arm"], r["route"]) for r in sel}:
            for m in LOWER_BETTER + HIGHER_BETTER + ("real_dino", "real_cnn"):
                by = {}
                for r in sel:
                    if (r["arm"], r["route"]) == (arm, route):
                        by.setdefault(r["fid"], []).append(r[m])
                if by:
                    out["means"][f"{arm}.{route}|K={slice_k}|{m}"] = class_boot(by, idx)
        for arm, route, ref in comparisons:
            for m in LOWER_BETTER + HIGHER_BETTER:
                by, cross = {}, False
                for r in sel:
                    if (r["arm"], r["route"]) != (arm, route):
                        continue
                    other = key.get((r["episode"],) + ref)
                    if other is None:
                        continue
                    if m == "cnn" and abs(r["real_cnn"] - other["real_cnn"]) > 1e-9:
                        cross = True                 # scored by another run's CNN instrument
                        break
                    d = r[m] - other[m] if m in LOWER_BETTER else other[m] - r[m]
                    by.setdefault(r["fid"], []).append(d)
                name = f"{arm}.{route} vs {ref[0]}.{ref[1]}|K={slice_k}|{m}"
                if cross:
                    out["cnn_cross_instrument"].append(name)
                elif by:
                    out["paired"][name] = class_boot(by, idx)
    # N2: the direct-minus-Meta-Diff gap at each training seed, and its spread across seeds.
    # Seed 12345 is the original pair (direct vs headline). Three seeds are too few to
    # bootstrap over seeds, so the spread is reported as the range and sample SD.
    def spread(pairs) -> dict:
        by_seed = {}
        for s, arm_route, ref in pairs:
            for m in LOWER_BETTER + HIGHER_BETTER:
                name = f"{arm_route[0]}.{arm_route[1]} vs {ref[0]}.{ref[1]}|K=pooled|{m}"
                if name in out["paired"]:
                    by_seed.setdefault(m, {})[str(s)] = out["paired"][name]
        res = {}
        for m, d in by_seed.items():
            vals = np.array([v["mean"] for v in d.values()])
            res[m] = dict(
                per_seed=d, n_seeds=len(vals), mean=float(vals.mean()),
                sd=float(vals.std(ddof=1)) if len(vals) > 1 else None,
                min=float(vals.min()), max=float(vals.max()),
                all_resolved_same_sign=bool(all(v["resolved"] for v in d.values())
                                            and (np.all(vals > 0) or np.all(vals < 0))))
        return res

    out["seed_spread"] = spread(
        [(HEADLINE_SEED, ("direct", "transport"), main)]
        + [(s, (f"direct_s{s}", "transport"), (f"meta_s{s}", "transport")) for s in seeds])
    if any(r["arm"] == "tfree" for r in rows):                                 # A1 seeds
        out["tfree_seed_spread"] = spread(
            [(HEADLINE_SEED, ("tfree", "transport"), main)]
            + [(s, (f"tfree_s{s}", "transport"), (f"meta_s{s}", "transport")) for s in tseeds])
    archived = REV / "experiments" / "B1_B3_test.jsonl"
    if archived.exists():
        old = {(r["episode"], r["route"]): r["sw"] for r in read_rows(archived)}
        gaps = [abs(r["sw"] - old[(r["episode"], r["route"])]) for r in rows
                if r["arm"] == "headline" and (r["episode"], r["route"]) in old
                and r["n_generated"] == 96]
        out["reproduction_vs_B1_B3"] = dict(n=len(gaps), max_abs_sw_gap=max(gaps) if gaps else None)
    (work / f"eval_summary{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out.get("reproduction_vs_B1_B3"), indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--ckpt-template", default="{run}_step50000.pt")
    ap.add_argument("--limit-classes", type=int, default=0, help="first N classes (smoke tests)")
    ap.add_argument("--only-k", type=int, default=0, help="restrict to one K_T (smoke tests)")
    ap.add_argument("--only-cor", default="", help="restrict to one corruption (smoke tests)")
    ap.add_argument("--n-samples", type=int, default=96)
    ap.add_argument("--instrument-epochs", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", type=int, nargs="*", default=[],
                    help="extra training seeds whose meta/direct checkpoints to score (N2)")
    ap.add_argument("--film", action="store_true",
                    help="score the FiLM arms: the paper's a8 run and the FiLM direct arm (N3)")
    ap.add_argument("--tfree", action="store_true",
                    help="score the transport-free (z_S, c) arms of tfree_arm.py (A1)")
    ap.add_argument("--tfree-seeds", type=int, nargs="*", default=[],
                    help="with --tfree: extra seeds of the tfree arm to score (A1)")
    ap.add_argument("--skip-transfer", action="store_true",
                    help="do not score the N1 coordinate-transfer routes")
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    if a.summarise_only:
        summarise(Path(a.work) / f"eval_rows{a.tag}.jsonl", Path(a.work), a.tag)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()

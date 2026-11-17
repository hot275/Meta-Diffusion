"""C4: the demographic scarcity sweep on Fitzpatrick17k.

    python scripts/c4_scarcity.py checkpoints/c_fitz_step50000.pt --split test

Abundant source-population evidence, scarce target-population evidence, and the question of
whether knowing the source task plus the learned relation beats every way of not knowing it.
The arms are the plan's, one per line of C4.

**Read this before reading the table.** The unit of replication is the *task*: a disease in
this experiment. Repeated source-support draws reduce within-task Monte Carlo noise but do not
create new tasks. Accordingly, every paired interval is formed from one mean difference per
held-out disease, never by flattening disease and repeat.

The random draw is reset for each (task, repeat), so all K_T values use nested target support,
the same source support and the same held-out target query. This makes both arm comparisons and
cross-budget target-data-equivalence comparisons paired.

The headline instrument is fixed, not trained: ``phototype_signature`` reads the individual
typology angle, which is monotone across all six Fitzpatrick levels on the real data
(45.6, 30.6, 21.4, 14.1, 6.1, -14.9) with nothing learned. The trained predictors are
secondary and print their own ceilings beside every verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from adaptation.budget import AdaptBudget                                 # noqa: E402
from adaptation.coordinate import adapt                                   # noqa: E402
from diffusion.sampler import ddim_sample, make_eps_fn                    # noqa: E402
from domains.fitzpatrick import load_fitzpatrick                          # noqa: E402
from episodes.fitzpatrick import FitzLoader, load_fitz_split              # noqa: E402
from evaluation.fitz_instruments import (                                 # noqa: E402
    condition_share, phenotype_target_share, phototype_signature,
    train_condition_instrument, train_phenotype_instrument,
)
from evaluation.metrics_analytic import energy_mmd, kid, sliced_wasserstein  # noqa: E402
from posthoc_controls import ci95, load_checkpoint                        # noqa: E402

METHOD = "correct source + transport"
PRIMARY_ARMS = [
    ("target only", "target_only", "encode the K_T target images, no source"),
    ("source reuse", "source_reuse_no_refine", "literal z_S, no transport or refinement"),
    ("population only", "relation_only", "the population relation with z_S zeroed"),
    ("wrong-task source + relation", "transport",
     "another disease's source coordinate plus relation, then the same K_T refinement"),
    (METHOD, "transport",
     "correct source coordinate plus learned transport, then K_T refinement"),
]
ZERO_SHOT_ARMS = [
    (name, "transport_no_refine" if strategy == "transport" else strategy, description)
    for name, strategy, description in PRIMARY_ARMS if name != "target only"
]


@torch.no_grad()
def generate(model, z, n: int, seed: int, steps: int, dev, size: int) -> torch.Tensor:
    gen = torch.Generator(device=dev).manual_seed(seed)
    return ddim_sample(model.schedule, make_eps_fn(model, z), (n, 3, size, size), dev,
                       n_steps=steps, eta=0.0, generator=gen, clip_x0=1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("--fitz-path", default="artifacts/fitzpatrick_split.json")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    # The plan's C4 grid is {1, 2, 5, 10, 20}. The Fitzpatrick run used {1,2,3,5,8,12,20},
    # which omits K_T = 10 -- and 10 is the point the plan's headline form needs ("the method
    # at K_T = 2 matches target-only at K_T = 10"). The default now follows the plan.
    ap.add_argument("--k-shots", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    ap.add_argument("--repeats", type=int, default=8,
                    help="paired Monte Carlo repeats per (task, K_T); reduces within-task "
                         "sampling noise but creates no new tasks")
    ap.add_argument("--n-samples", type=int, default=96)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--film-ckpt", default=None,
                    help="optional matched FiLM checkpoint; adds FiLM + transport")
    ap.add_argument("--label-field", default="label",
                    help="annotation column used by the frozen semantic instrument; the "
                         "family protocol uses nine_partition_label")
    ap.add_argument("--headline-no-refine", action="store_true",
                    help="use frozen linear transport without target-time coordinate "
                         "refinement for correct/wrong-source headline arms")
    ap.add_argument("--wrong-source-maps", default=None,
                    help="optional JSON mapping from replacement wrong-arm names to "
                         "{target_condition: source_condition}; used by the locked "
                         "hierarchical disease control")
    ap.add_argument("--zero-shot", action="store_true",
                    help="run K_T=0 with the four source/relation arms; target-only is "
                         "undefined and omitted")
    ap.add_argument("--no-instruments", action="store_true",
                    help="skip the two trained predictors; the fixed ITA statistic and the "
                         "distributional metrics still report")
    ap.add_argument("--instrument-split-only", action="store_true",
                    help="train frozen instruments only from the verified, deduplicated "
                         "images allocated by the supplied manifest")
    ap.add_argument("--representation-only", action="store_true",
                    help="evaluate only additive-basis correct-source transport and the "
                         "matched FiLM arm; intended for k/task-scarcity representation "
                         "sweeps where the five demographic controls were already secured")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--grid-out", default=None)
    ap.add_argument("--progress", type=int, default=0, metavar="N")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, tr, cfg, step, used_ema = load_checkpoint(a.ckpt, dev)
    size = model.image_size

    path = a.fitz_path if os.path.isabs(a.fitz_path) else os.path.join(_ROOT, a.fitz_path)
    split = load_fitz_split(path)
    k_shots = [0] if a.zero_shot else a.k_shots
    if max(k_shots) > split.max_k:
        raise SystemExit(f"the split reserves {split.max_k} target support images; "
                         f"K_T={max(k_shots)} asked for")

    film = None
    if a.film_ckpt:
        film = load_checkpoint(a.film_ckpt, dev)
        if film[3].model.score_model != "film":
            raise SystemExit(f"{a.film_ckpt} is not a FiLM checkpoint "
                             f"(score_model={film[3].model.score_model})")
        if film[0].image_size != size:
            raise SystemExit("basis and FiLM checkpoints use different image sizes")
        film_path = film[3].episodes.fitz_path
        if os.path.basename(film_path) != os.path.basename(path):
            raise SystemExit("basis and FiLM checkpoints were trained on different splits")

    arms = list(ZERO_SHOT_ARMS if a.zero_shot else PRIMARY_ARMS)
    wrong_source_maps = None
    if a.wrong_source_maps:
        map_path = (a.wrong_source_maps if os.path.isabs(a.wrong_source_maps)
                    else os.path.join(_ROOT, a.wrong_source_maps))
        with open(map_path, encoding="utf-8") as f:
            wrong_source_maps = json.load(f)
        replacement = [(name, "transport", "pre-registered mapped wrong source")
                       for name in wrong_source_maps]
        arms = [arm for arm in arms if arm[0] != "wrong-task source + relation"]
        insert_at = next(i for i, arm in enumerate(arms) if arm[0] == METHOD)
        arms[insert_at:insert_at] = replacement
    if a.headline_no_refine:
        arms = [(name, "transport_no_refine" if strategy == "transport" else strategy,
                 description.replace("then the same K_T refinement",
                                     "with no target-time refinement").replace(
                                     "then K_T refinement", "with no target-time refinement"))
                for name, strategy, description in arms]
    if film is not None:
        arms.append(("FiLM + transport", "film_transport",
                     "matched FiLM checkpoint, correct source plus transport"))
    if a.representation_only:
        if a.zero_shot:
            raise SystemExit("--representation-only is for the few-shot representation sweep")
        if film is None:
            raise SystemExit("--representation-only requires --film-ckpt")
        arms = [arm for arm in arms if arm[0] in (METHOD, "FiLM + transport")]

    print(f"checkpoint {os.path.basename(a.ckpt)}  step {step}  "
          f"weights {'EMA' if used_ema else 'raw'}")
    print(f"arm        {cfg.model.score_model} / {cfg.model.backbone}  k={cfg.model.k}  "
          f"transport {cfg.model.transport_kind}")
    if film is not None:
        print(f"FiLM arm   {os.path.basename(a.film_ckpt)}  step {film[4]}  "
              f"transport {film[3].model.transport_kind}")
    print(f"split      {os.path.basename(path)}  checksum {split.checksum[:12]}...  "
          f"{split.relation['source']} -> {split.relation['target']}")
    print(f"sampling   DDIM eta=0, {a.ddim_steps} steps, {a.n_samples} samples per cell, "
          f"{size}x{size}")

    # every image any stream will ask for, so decoding touches nothing else
    raw = load_fitzpatrick(image_size=size, hashes=split.all_hashes(),
                           label_field=a.label_field)
    loader = FitzLoader(raw, split, a.split, device=dev, query_batch=512,
                        k_shots=tuple(k_shots), seed=a.seed)
    conditions = split.names(a.split)
    print(f"tasks      {len(conditions)} held-out conditions: {', '.join(conditions)}")
    for c in conditions:
        print(f"             {c:<44} {len(split.conditions[c].tgt_query)} held-out "
              f"target images")

    budget = AdaptBudget(steps=cfg.adapt.steps, lr=cfg.adapt.lr, beta0=cfg.adapt.beta0,
                         noise_batch=cfg.adapt.noise_batch)

    # ---- the instruments -----------------------------------------------------------
    ph_rep = cd_rep = None
    if not a.no_instruments:
        print()
        instrument_hashes = split.all_hashes() if a.instrument_split_only else None
        full = load_fitzpatrick(image_size=size, hashes=instrument_hashes, verbose=False,
                                label_field=a.label_field)
        excl = {h for c in split.conditions.values() for h in c.tgt_query}
        test_h = {h for n in split.names(a.split)
                  for h in split.conditions[n].all_hashes()}
        ph_rep = train_phenotype_instrument(full, exclude=excl, test_hashes=test_h,
                                           device=dev, seed=a.seed,
                                           source_phototypes=split.config.get(
                                               "source_phototypes", [1, 2, 3]),
                                           target_phototypes=split.config.get(
                                               "target_phototypes", [4, 5, 6]))
        cd_rep = train_condition_instrument(full, exclude=excl, device=dev,
                                           must_include=tuple(conditions), seed=a.seed)
        del full

    # ---- the real reference sets, and the scale the fixed statistic is compared on ---
    real = {c: loader.sample(k_shot=1, condition=c).tgt_query for c in conditions}
    all_real_sig = torch.cat([phototype_signature(v) for v in real.values()])
    sig_sd = all_real_sig.std(0).clamp_min(1e-6)
    print("\nthe fixed population statistic on the real held-out target sets")
    print(f"  {'condition':<44}{'ITA':>9}{'L*':>9}{'b*':>9}{'a*':>9}   n")
    for c in conditions:
        s = phototype_signature(real[c]).mean(0)
        print(f"  {c:<44}" + "".join(f"{float(v):>9.2f}" for v in s)
              + f"   {real[c].shape[0]}")
    src_ref = {c: loader.sample(k_shot=1, condition=c).src_support for c in conditions}
    print("  -- for contrast, the source-population support of each task --")
    for c in conditions:
        s = phototype_signature(src_ref[c]).mean(0)
        print(f"  {c:<44}" + "".join(f"{float(v):>9.2f}" for v in s))

    # ---- the sweep -----------------------------------------------------------------
    # res[arm][k][condition] = list over repeats
    res = {name: {k: {c: {m: [] for m in ("sig", "sw", "mmd", "ita", "ph", "cls")}
                      for c in conditions} for k in k_shots} for name, _, _ in arms}
    feat_gen: dict[tuple[str, int], list[torch.Tensor]] = {}
    feat_real: list[torch.Tensor] = []
    grid_rows: dict[str, list[torch.Tensor]] = {n: [] for n, _, _ in arms}
    grid_real: list[torch.Tensor] = []
    k_grid = min(k_shots)

    total = len(conditions) * len(k_shots) * a.repeats
    done, t0 = 0, time.time()
    for ci, c in enumerate(conditions):
        others = [o for o in conditions if o != c]
        for k in k_shots:
            for r in range(a.repeats):
                # Same source and held-out target query across K_T; target support is a
                # nested prefix of the split's reserved stream.
                cell_seed = a.seed + 10000 * ci + r
                loader.rng = np.random.default_rng(cell_seed)
                b = loader.sample(k_shot=k, condition=c)
                real_c = real[c]
                real_sig = phototype_signature(real_c).mean(0)
                seed = cell_seed + 500000                    # shared across K and arms
                loader.rng = np.random.default_rng(cell_seed + 1000000)
                with torch.no_grad():
                    z_wrong = enc(loader.sample(k_shot=1,
                                                condition=others[r % len(others)]).src_support)
                    z_wrong_mapped = {}
                    if wrong_source_maps is not None:
                        for arm_name, mapping in wrong_source_maps.items():
                            if c not in mapping:
                                raise SystemExit(f"wrong-source map {arm_name!r} has no "
                                                 f"entry for target {c!r}")
                            source_name = mapping[c]
                            if source_name not in split.conditions:
                                raise SystemExit(f"mapped source {source_name!r} is absent "
                                                 "from the frozen split")
                            z_wrong_mapped[arm_name] = enc(loader.sample(
                                k_shot=1, condition=source_name).src_support)
                want_grid = (a.grid_out and k == k_grid and r == 0)
                if want_grid:
                    grid_real.append(real_c[:3].cpu())
                for name, strat, _ in arms:
                    if name == "FiLM + transport":
                        run_model, run_enc, run_tr, run_cfg = film[0], film[1], film[2], film[3]
                        run_strat = ("transport_no_refine"
                                     if a.zero_shot or a.headline_no_refine else "transport")
                    else:
                        run_model, run_enc, run_tr, run_cfg = model, enc, tr, cfg
                        run_strat = strat
                    if name == "wrong-task source + relation":
                        ov = z_wrong
                    elif wrong_source_maps is not None and name in wrong_source_maps:
                        ov = z_wrong_mapped[name]
                    else:
                        ov = None
                    rgen = torch.Generator(device=dev).manual_seed(seed + 1)
                    st = adapt(run_strat, run_model, run_enc, run_tr, b, budget,
                               run_cfg.diffusion.loss_weighting,
                               z_s_override=ov, generator=rgen)
                    x = generate(run_model, st.z, a.n_samples, seed,
                                 a.ddim_steps, dev, size)
                    if want_grid:
                        grid_rows[name].append(x[:3].cpu())
                    cell = res[name][k][c]
                    sig = phototype_signature(x).mean(0)
                    cell["sig"].append(float((((sig - real_sig) / sig_sd) ** 2).sum().sqrt()))
                    cell["ita"].append(float(sig[0]))
                    fa, fb = x.flatten(1), real_c.flatten(1)
                    g = torch.Generator(device=dev).manual_seed(0)
                    cell["sw"].append(sliced_wasserstein(fa, fb, n_proj=256, generator=g))
                    cell["mmd"].append(energy_mmd(fa[:64], fb[:64]))
                    if ph_rep is not None:
                        cell["ph"].append(phenotype_target_share(ph_rep, x))
                        cell["cls"].append(condition_share(cd_rep, x, c))
                        with torch.no_grad():
                            feat_gen.setdefault((name, k), []).append(
                                cd_rep.model.features(x).cpu())
                done += 1
                if a.progress and done % a.progress == 0:
                    rate = (time.time() - t0) / done
                    print(f"  {done}/{total} cells, {rate:.1f}s each, "
                          f"~{rate * (total - done) / 60:.0f} min left",
                          file=sys.stderr, flush=True)
        if cd_rep is not None:
            with torch.no_grad():
                feat_real.append(cd_rep.model.features(real[c]).cpu())

    # ---- tables --------------------------------------------------------------------
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    def per_task(metric: str, title: str, note: str, higher: bool = False) -> None:
        emit(f"\n\n{title}")
        emit(f"  {note}")
        for c in conditions:
            emit(f"\n  -- {c} --")
            hdr = f"  {'arm':<30}" + "".join(f"{'K_T=' + str(k):>16}" for k in k_shots)
            emit(hdr)
            emit("  " + "-" * (len(hdr) - 3))
            for name, _, _ in arms:
                row = f"  {name:<30}"
                for k in k_shots:
                    mu, h = ci95(res[name][k][c][metric])
                    row += f"{mu:>10.3f} +-{h:<4.3f}" if not math.isnan(h) \
                        else f"{mu:>10.3f}      "
                emit(row)
        emit(f"\n  -- across the {len(conditions)} tasks, interval over tasks --")
        hdr = f"  {'arm':<30}" + "".join(f"{'K_T=' + str(k):>16}" for k in k_shots)
        emit(hdr)
        emit("  " + "-" * (len(hdr) - 3))
        for name, _, _ in arms:
            row = f"  {name:<30}"
            for k in k_shots:
                per = [float(np.mean(res[name][k][c][metric])) for c in conditions]
                mu, h = ci95(per)
                row += f"{mu:>10.3f} +-{h:<4.3f}"
            emit(row)

    per_task("sig", "distance from the real target population, in phototype-statistic space",
             "lower is better; the instrument is fixed (ITA, L*, b*, a*) and trains nothing")
    per_task("sw", "sliced Wasserstein distance to the real held-out target set, pixel space",
             "lower is better; intervals treat diseases, not images, as independent units")
    per_task("mmd", "energy MMD to the real held-out target set, pixel space",
             "lower is better; the small-sample distributional cross-check to sliced Wasserstein")
    per_task("ita", "the individual typology angle of the generated set",
             "not a distance: read it against the real target row printed above, and against "
             "the source row. higher = lighter skin")
    if ph_rep is not None:
        ceil = "  ".join(f"{k} {100*v:.1f}%" for k, v in ph_rep.accuracy.items())
        per_task("ph", f"share of samples the population predictor calls "
                 f"{split.relation['target']}",
                 f"higher is better; the predictor's own ceiling: {ceil} (chance 50.0%)")
        cc = "  ".join(f"{k} {100*v:.1f}%" for k, v in cd_rep.accuracy.items())
        per_task("cls", "share of samples the condition predictor calls the right condition",
                 f"higher is better; ceiling {cc}, chance {100*cd_rep.chance:.1f}% -- a "
                 f"ceiling near chance means this row is uninformative, not that the arms agree")

    # ---- the plan's question, as paired differences over tasks ----------------------
    emit("\n\n" + ("the representation comparison: additive basis against matched FiLM"
                    if a.representation_only else
                    "the claim: correct source plus learned relation against every way of not "
                    "having it"))
    emit("  paired within (task, K_T, repeat); positive = correct-source transport is better")
    pairs = [(f"vs {name}", name) for name, _, _ in arms if name != METHOD]
    for metric, what in (("sig", "phototype-statistic space"),
                         ("sw", "sliced Wasserstein, pixel space"),
                         ("mmd", "energy MMD, pixel space")):
        emit(f"\n  {what}")
        hdr = f"  {'comparison':<34}" + "".join(f"{'K_T=' + str(k):>18}" for k in k_shots)
        emit(hdr)
        emit("  " + "-" * (len(hdr) - 3))
        for label, other in pairs:
            row = f"  {label:<34}"
            for k in k_shots:
                d = [float(np.mean(np.asarray(res[other][k][c][metric]) -
                                   np.asarray(res[METHOD][k][c][metric])))
                     for c in conditions]
                mu, h = ci95(d)
                row += f"{mu:>+11.4f} +-{h:<5.4f}{'*' if abs(mu) > h else ' '}"
            emit(row)
    emit("\n  * = the 95% interval over disease-level mean paired differences excludes zero.")
    emit("    Repeats reduce within-disease noise; they are not counted as independent tasks.")

    # Cross-budget paired comparison requested by the protocol. Because source/query draws and
    # generation noise are reset per (task, repeat), K_T=2 and each target-only budget are paired.
    equivalence_out: dict[str, dict] = {}
    if not a.zero_shot and 2 in k_shots and "target only" in res:
        emit("\n\ntarget-data equivalence: correct-source transport at K_T=2 vs target only")
        emit("  positive = transport at K_T=2 has the lower distance; interval is over diseases")
        for metric, what in (("sig", "phototype-statistic distance"),
                             ("sw", "sliced Wasserstein"),
                             ("mmd", "energy MMD")):
            emit(f"\n  {what}")
            hdr = f"  {'target-only budget':<24}{'paired difference':>24}{'reading':>24}"
            emit(hdr)
            emit("  " + "-" * (len(hdr) - 3))
            rows = []
            for k in k_shots:
                d = [float(np.mean(np.asarray(res["target only"][k][c][metric]) -
                                   np.asarray(res[METHOD][2][c][metric])))
                     for c in conditions]
                mu, h = ci95(d)
                reading = "interval contains zero" if abs(mu) <= h else (
                    "transport K=2 lower" if mu > 0 else "target only lower")
                emit(f"  {'K_T=' + str(k):<24}{mu:>+12.4f} +-{h:<8.4f}{reading:>24}")
                rows.append((k, mu, h, d, reading))
            closest = min(rows, key=lambda row: abs(row[1]))
            equivalence_out[metric] = {
                "reference_method": METHOD, "reference_k": 2,
                "comparisons": {str(k): {"mean": mu, "half_width_95": h,
                                           "per_task": d, "reading": reading}
                                for k, mu, h, d, reading in rows},
                "closest_target_only_k": closest[0],
            }
            emit(f"  closest point estimate: target only K_T={closest[0]}; this is a paired "
                 "compatibility reading, not a formal equivalence test")

    kid_reason = ""
    kid_ok = bool(feat_gen and feat_real and cd_rep is not None)
    if kid_ok:
        heldout_acc = float(cd_rep.accuracy.get("held-out", float("nan")))
        min_acc = max(0.10, 5.0 * cd_rep.chance)
        n_real_feat = int(sum(x.shape[0] for x in feat_real))
        if not math.isfinite(heldout_acc) or heldout_acc < min_acc:
            kid_ok = False
            kid_reason = (f"condition feature extractor held-out accuracy {heldout_acc:.3f} "
                          f"is below the prespecified usefulness threshold {min_acc:.3f}")
        elif n_real_feat < 100:
            kid_ok = False
            kid_reason = f"only {n_real_feat} real target features are available (<100)"

    if kid_ok:
        emit("\n\npooled KID against the real target sets, condition-instrument feature "
             "space (x1000)")
        emit("  lower is better; standard estimator, local feature space, so these compare "
             "arms here and nothing published")
        fr = torch.cat(feat_real)
        hdr = f"  {'arm':<30}" + "".join(f"{'K_T=' + str(k):>16}" for k in k_shots)
        emit(hdr)
        emit("  " + "-" * (len(hdr) - 3))
        kid_out: dict[str, dict[str, list[float]]] = {}
        for name, _, _ in arms:
            row, kid_out[name] = f"  {name:<30}", {}
            for k in k_shots:
                fg = torch.cat(feat_gen[(name, k)])
                gk = torch.Generator().manual_seed(a.seed)
                mu, h = kid(fg, fr, subset_size=min(100, fg.shape[0], fr.shape[0]),
                            n_subsets=100, generator=gk)
                kid_out[name][str(k)] = [mu, h, int(fg.shape[0]), int(fr.shape[0])]
                row += f"{1000*mu:>10.3f} +-{1000*h:<4.3f}"
            emit(row)
    else:
        kid_out = {}
        if feat_gen and feat_real:
            emit(f"\n\npooled KID skipped: {kid_reason}")

    emit("\n\nwhat this can and cannot support")
    emit(f"  The full verified and cleaned archive supplies {len(conditions)} held-out disease "
         "tasks.")
    emit("  Paired intervals use one mean difference per disease. They are statistically valid")
    emit("  for this split but necessarily imprecise with four test diseases; repeat-level noise")
    emit("  is averaged within disease and never treated as independent evidence.")

    if a.json_out:
        out = a.json_out if os.path.isabs(a.json_out) else os.path.join(_ROOT, a.json_out)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        payload = {
            "checkpoint": os.path.basename(a.ckpt), "step": step, "split": a.split,
            "k_shots": k_shots, "zero_shot": a.zero_shot,
            "repeats": a.repeats, "n_samples": a.n_samples,
            "ddim_steps": a.ddim_steps, "seed": a.seed, "image_size": size,
            "instrument_split_only": a.instrument_split_only,
            "arm": cfg.model.score_model, "transport_kind": cfg.model.transport_kind,
            "split_checksum": split.checksum, "conditions": conditions,
            "wrong_source_maps": wrong_source_maps,
            "arms": [{"name": n, "strategy": s, "description": d} for n, s, d in arms],
            "real_signature": {c: phototype_signature(real[c]).mean(0).tolist()
                               for c in conditions},
            "source_signature": {c: phototype_signature(src_ref[c]).mean(0).tolist()
                                 for c in conditions},
            "n_real": {c: int(real[c].shape[0]) for c in conditions},
            "per_cell": {n: {str(k): res[n][k] for k in k_shots} for n, _, _ in arms},
            "kid_pooled": kid_out,
            "target_data_equivalence": equivalence_out,
        }
        if film is not None:
            payload["film_checkpoint"] = {
                "checkpoint": os.path.basename(a.film_ckpt), "step": film[4],
                "transport_kind": film[3].model.transport_kind,
            }
        if ph_rep is not None:
            payload["instrument_ceilings"] = {
                "phenotype": ph_rep.accuracy, "condition": cd_rep.accuracy,
                "condition_n_way": cd_rep.n_classes}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        emit(f"\nper-cell values written to {a.json_out}")

    txt = os.path.splitext(a.json_out)[0] + ".txt" if a.json_out else None
    if txt:
        with open(txt, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    if a.grid_out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = [n for n, _, _ in arms] + ["real target"]
        rows = [torch.cat(grid_rows[n], dim=0) for n, _, _ in arms] + [torch.cat(grid_real)]
        n_show = min(9, rows[0].shape[0])
        fig, axes = plt.subplots(len(rows), n_show,
                                 figsize=(n_show * 1.15, len(rows) * 1.28))
        for r, (lab, row) in enumerate(zip(labels, rows)):
            for cc in range(n_show):
                ax = axes[r, cc]
                ax.imshow(((row[cc].permute(1, 2, 0) + 1) / 2).clamp(0, 1).numpy())
                ax.set_xticks([]); ax.set_yticks([])
                if cc == 0:
                    ax.set_ylabel(lab, fontsize=8, rotation=0, ha="right", va="center")
        fig.suptitle(f"one shared initial noise down each column, K_T = {k_grid}; "
                     "the bottom row is real held-out target data", fontsize=9)
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.grid_out) or ".", exist_ok=True)
        fig.savefig(a.grid_out, dpi=130)
        print(f"\ngrid written to {a.grid_out}")


if __name__ == "__main__":
    main()

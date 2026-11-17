"""Validation-select and evaluate the unconstrained CIFAR full-fine-tuning reference.

Selection uses held-out validation classes and chooses (steps, learning rate) separately
for each K_T on pixel sliced Wasserstein distance.  Evaluation then freezes those choices
and compares full fine-tuning with target-only coordinate adaptation and zero-target
correct-source transport on a requested split.  All arms share episodes and generation
noise; the test split must only be used after the budget file is fixed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from adaptation.budget import AdaptBudget                              # noqa: E402
from adaptation.coordinate import adapt                                # noqa: E402
from diffusion.sampler import ddim_sample, make_eps_fn                  # noqa: E402
from domains.cifar100 import load_cifar100                              # noqa: E402
from episodes.domainshift import DomainShiftLoader, load_domainshift    # noqa: E402
from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein  # noqa: E402
from posthoc_controls import ci95, load_checkpoint                      # noqa: E402


@torch.no_grad()
def generate(model, z, n: int, seed: int, steps: int, dev) -> torch.Tensor:
    gen = torch.Generator(device=dev).manual_seed(seed)
    return ddim_sample(model.schedule, make_eps_fn(model, z), (n, 3, 32, 32), dev,
                       n_steps=steps, eta=0.0, generator=gen, clip_x0=1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("--mode", choices=("select", "evaluate"), required=True)
    ap.add_argument("--domainshift-path", default="artifacts/cifar100_domainshift_c3.json")
    ap.add_argument("--split", choices=("train", "val", "test"), default=None)
    ap.add_argument("--n-classes", type=int, default=None)
    ap.add_argument("--k-shots", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--ft-steps", type=int, nargs="+", default=[25, 100, 400])
    ap.add_argument("--ft-lrs", type=float, nargs="+", default=[1e-5, 1e-4])
    ap.add_argument("--budget-out", default="handoff/results/A9_cifar_ft_budget.json")
    ap.add_argument("--budget", default=None)
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--n-samples", type=int, default=96)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--progress", type=int, default=3)
    a = ap.parse_args()

    if a.mode == "select":
        which = a.split or "val"
        n_classes = a.n_classes or 4
    else:
        which = a.split or "test"
        n_classes = a.n_classes or 20
        if not a.budget:
            ap.error("--mode evaluate requires --budget")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, tr, cfg, step, used_ema = load_checkpoint(a.ckpt, dev)
    ds_path = a.domainshift_path
    if not os.path.isabs(ds_path):
        ds_path = os.path.join(_ROOT, ds_path)
    split = load_domainshift(ds_path)
    raw = load_cifar100()
    loader = DomainShiftLoader(raw, split, which, device=dev,
                               enc_source_images=cfg.episodes.enc_source_images,
                               query_batch=128, seed=a.seed)
    fids = split.fine_ids(which)[:n_classes]
    cors = tuple(split.config.corruptions)

    episodes = []
    for fid in fids:
        loader.fids = [fid]
        for cor in cors:
            for k in a.k_shots:
                episodes.append({"fid": fid, "cor": cor, "k": k,
                                 "batch": loader.sample(k_shot=k, corruption=cor)})

    base = AdaptBudget(steps=cfg.adapt.steps, lr=cfg.adapt.lr, beta0=cfg.adapt.beta0,
                       noise_batch=cfg.adapt.noise_batch)
    if a.mode == "select":
        grid = [(s, lr) for s in a.ft_steps for lr in a.ft_lrs]
        arms = [(f"full_ft J={s} lr={lr:g}", "full_ft", s, lr) for s, lr in grid]
        frozen_budget = None
    else:
        with open(a.budget, encoding="utf-8") as f:
            frozen_budget = {int(k): v for k, v in json.load(f)["chosen"].items()}
        if set(a.k_shots) - set(frozen_budget):
            raise SystemExit("budget file does not cover every requested K_T")
        arms = [("target only", "target_only", None, None),
                ("transport", "transport_no_refine", None, None),
                ("full fine-tune", "full_ft", None, None)]

    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    emit(f"CIFAR full fine-tuning reference -- {a.mode}")
    emit("=" * 78)
    emit(f"checkpoint {os.path.basename(a.ckpt)} step {step} "
         f"({'EMA' if used_ema else 'raw'}), split {which}, {len(fids)} classes")
    emit(f"episodes {len(episodes)} = {len(fids)} classes x {len(cors)} relations x "
         f"{len(a.k_shots)} K_T values; K_T={a.k_shots}")
    emit(f"generation {a.n_samples} samples, DDIM {a.ddim_steps}; paired seed {a.seed}")
    if a.mode == "evaluate" and which == "test":
        emit("TEST STATUS: budgets are frozen from the supplied validation result; no test "
             "quantity is used for selection.")

    metrics = ("sw", "mmd")
    res = {name: {str(k): {m: [] for m in metrics} for k in a.k_shots}
           for name, _, _, _ in arms}
    t0 = time.time()
    for i, ep in enumerate(episodes):
        b, k = ep["batch"], ep["k"]
        real = b.tgt_query
        fr = real.flatten(1)
        seed = a.seed + 100 * i
        for name, strat, grid_steps, grid_lr in arms:
            if strat == "full_ft":
                if a.mode == "select":
                    steps, lrw = int(grid_steps), float(grid_lr)
                else:
                    steps = int(frozen_budget[k]["steps"])
                    lrw = float(frozen_budget[k]["lr_weights"])
                bud = base.replace(steps=steps, lr_weights=lrw)
            else:
                bud = base
            rgen = torch.Generator(device=dev).manual_seed(seed + 1)
            st = adapt(strat, model, enc, tr, b, bud, cfg.diffusion.loss_weighting,
                       generator=rgen)
            gm = st.model if st.model is not None else model
            x = generate(gm, st.z, a.n_samples, seed, a.ddim_steps, dev)
            fg = x.flatten(1)
            g = torch.Generator(device=dev).manual_seed(0)
            res[name][str(k)]["sw"].append(
                sliced_wasserstein(fg, fr, n_proj=256, generator=g))
            res[name][str(k)]["mmd"].append(energy_mmd(fg[:64], fr[:64]))
            del st, x, fg
        if a.progress and (i + 1) % a.progress == 0:
            rate = (time.time() - t0) / (i + 1)
            print(f"  {i + 1}/{len(episodes)} episodes, {rate:.1f}s each, "
                  f"~{rate * (len(episodes) - i - 1) / 60:.0f} min left",
                  file=sys.stderr, flush=True)

    for metric, title in (("sw", "pixel sliced Wasserstein"),
                          ("mmd", "pixel energy distance")):
        emit("")
        emit(f"{title} (lower is better)")
        hdr = f"  {'arm':<28}" + "".join(f"{'K_T=' + str(k):>18}" for k in a.k_shots)
        emit(hdr)
        emit("  " + "-" * (len(hdr) - 3))
        for name, _, _, _ in arms:
            row = f"  {name:<28}"
            for k in a.k_shots:
                mu, h = ci95(res[name][str(k)][metric])
                row += f"{mu:>11.4f} +-{h:<5.4f}"
            emit(row)

    chosen = None
    if a.mode == "select":
        chosen = {}
        emit("")
        emit("validation-selected full-fine-tuning budget by K_T (minimum mean SW)")
        for k in a.k_shots:
            best = min(arms, key=lambda x: np.mean(res[x[0]][str(k)]["sw"]))
            chosen[str(k)] = {"steps": int(best[2]), "lr_weights": float(best[3]),
                              "mean_sw": float(np.mean(res[best[0]][str(k)]["sw"]))}
            emit(f"  K_T={k:<3} steps={best[2]:<4} lr_weights={best[3]:g} "
                 f"mean SW={chosen[str(k)]['mean_sw']:.4f}")
        budget_path = a.budget_out if os.path.isabs(a.budget_out) else os.path.join(_ROOT, a.budget_out)
        with open(budget_path, "w", encoding="utf-8") as f:
            json.dump({"chosen": chosen, "selected_on": which,
                       "selection_classes": fids, "checkpoint": os.path.basename(a.ckpt),
                       "grid": {"steps": a.ft_steps, "lr_weights": a.ft_lrs}}, f, indent=1)
        emit(f"budget written to {a.budget_out}")
    else:
        emit("")
        emit("paired differences (control - transport; positive means transport is closer)")
        for metric in metrics:
            emit(f"  {metric}")
            for name in ("target only", "full fine-tune"):
                row = f"    {name:<20}"
                for k in a.k_shots:
                    d = np.asarray(res[name][str(k)][metric]) - np.asarray(
                        res["transport"][str(k)][metric])
                    mu, h = ci95(d.tolist())
                    row += f"{mu:>+11.4f} +-{h:<5.4f}{'*' if abs(mu) > h else ' '}"
                emit(row)
        emit("  * = the 95% episode-level interval excludes zero")

    prefix = a.out_prefix or ("handoff/results/A9_cifar_ft_select" if a.mode == "select"
                              else "handoff/results/A9_cifar_full_ft")
    out = prefix if os.path.isabs(prefix) else os.path.join(_ROOT, prefix)
    with open(out + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    payload = {"mode": a.mode, "checkpoint": os.path.basename(a.ckpt), "step": step,
               "split": which, "classes": fids, "k_shots": a.k_shots,
               "episodes": [{"fid": e["fid"], "cor": e["cor"], "k": e["k"]}
                            for e in episodes],
               "per_episode": res, "frozen_budget": frozen_budget}
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"written to {prefix}.txt and .json")


if __name__ == "__main__":
    main()

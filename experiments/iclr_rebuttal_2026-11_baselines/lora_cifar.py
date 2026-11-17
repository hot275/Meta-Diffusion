"""ICLR 2027 rebuttal, external baselines: LoRA and source-initialised LoRA on CIFAR-100.

Backbone: the headline checkpoint cifar_ds3_step50000.pt (SHA-256 be2b86b158cf...), EMA
weights, frozen. Low-rank adapters (LoRA) are attached to every Conv2d and Linear layer of
the U-Net backbone and to the base noise head; the basis head, encoder and transport map
stay frozen and carry no adapters. Only the adapters are trained.

Two variants, identical in adapters, data, optimiser, noise draws and dropout stream; they
differ only in the task coordinate the generator is conditioned on, which is held fixed:

    lora      z = 0                      same conditioning as the full fine-tuning route
                                         (adaptation.coordinate.full_finetune fixes z = 0)
    src_lora  z = z~_T = A z_S + b_c     exactly the coordinate of the zero-target
                                         transport route (strategy transport_no_refine);
                                         with zero updates it reproduces transport

Training objective: the same denoising loss and (t, eps) stream as full fine-tuning,
on the K_T target-support images only, noise batch cfg.adapt.noise_batch (32), Adam, the
U-Net in train mode (dropout on, global RNG seeded with episode seed + 2).

Selection (validation classes only): the first 4 validation classes in split-file order,
the same episodes and per-K_T rule (minimum mean pixel SW) that froze the full fine-tuning
budget of Table 1B (A9). Grid: rank {4, 16} x adapter lr {1e-4, 1e-3} x updates
{0, 25, 100, 400}; chosen separately for each variant and K_T.

Test: the 180 Table 1B test episodes (20 held-out classes x 3 corruptions x K_T in
{1, 5, 20}), paired by episode and DDIM seed (4321 + 100 i) with transport, target-only
and full fine-tuning, all regenerated in this run and scored by one instrument instance:
pixel SW (256 projections), energy MMD, DINO-100 requested-class fraction and the 20-way
CNN class consistency (evaluate_arms.py scorers).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARMS = REPO / "experiments" / "iclr_rebuttal_2026-11"
WORK = HERE / "work"
GRID_RANK = (4, 16)
GRID_LR = (1e-4, 1e-3)
GRID_STEPS = (0, 25, 100, 400)
VAL_CLASSES = 4
VARIANTS = ("lora", "src_lora")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EA = _load("evaluate_arms_ro", ARMS / "evaluate_arms.py")   # imported, never edited
B = EA.load_b()                                              # run_additional_cifar (frozen)

import torch                                                  # noqa: E402
from torch import nn                                          # noqa: E402
from adaptation.budget import AdaptBudget                     # noqa: E402  (engine on sys.path via B)
from diffusion.forward import q_sample                        # noqa: E402
from diffusion.losses import denoising_loss                   # noqa: E402


# ---------------------------------------------------------------------------------------
# LoRA modules
# ---------------------------------------------------------------------------------------

class LoRAConv2d(nn.Module):
    """y = W x + (alpha / r) * Up(Down(x)); Down has the base kernel, stride and padding,
    Up is 1x1 and zero-initialised, so the wrapped layer starts exactly at the base layer."""

    def __init__(self, base: nn.Conv2d, rank: int, alpha: float):
        super().__init__()
        assert base.groups == 1, "grouped convolution not expected in this backbone"
        self.base = base
        self.down = nn.Conv2d(base.in_channels, rank, base.kernel_size, base.stride,
                              base.padding, base.dilation, bias=False)
        self.up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


def attach_lora(model, rank: int, alpha: float | None = None):
    """A deep copy of the score model with adapters on backbone + base head. Returns the
    copy and its adapter parameters; every original weight is frozen."""
    alpha = float(rank if alpha is None else alpha)       # scale alpha / r = 1
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(False)
    targets = []
    for root_name, root in (("backbone", m.backbone), ("", m)):
        for name, mod in list(root.named_modules()):
            if root_name == "" and name != "base_head":
                continue                                    # only the base head outside the backbone
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                targets.append((root, name))
    n_wrapped = 0
    for root, name in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        base = getattr(parent, attr)
        wrap = LoRAConv2d(base, rank, alpha) if isinstance(base, nn.Conv2d) else LoRALinear(base, rank, alpha)
        wrap.to(next(base.parameters()).device)
        setattr(parent, attr, wrap)
        n_wrapped += 1
    params = [p for n, p in m.named_parameters() if ".down." in n or ".up." in n]
    for p in params:
        p.requires_grad_(True)
    assert all(not p.requires_grad for n, p in m.named_parameters()
               if not (".down." in n or ".up." in n)), "a base weight is trainable"
    assert not any(isinstance(x, (LoRAConv2d, LoRALinear)) for x in m.basis_head.modules())
    return m, params, n_wrapped


def lora_train(model, z, tgt, rank, lr, max_steps, snap_steps, noise_batch, weighting,
               gen, dropout_seed, dev):
    """Train adapters to max_steps; return {step: adapter state} for each snap step and
    the adaptation seconds to reach it. Mirrors full_finetune line for line except that
    only adapter parameters are optimised and z is the variant's fixed coordinate."""
    torch.manual_seed(dropout_seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(dropout_seed)
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    m, params, n_wrapped = attach_lora(model, rank)
    m.train()
    opt = torch.optim.Adam(params, lr=lr)
    n = int(tgt.shape[0])
    zb = None
    snaps, secs, losses = {}, {}, []

    def snap(step):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        secs[step] = time.perf_counter() - t0
        snaps[step] = {k: v.detach().clone() for k, v in m.state_dict().items()
                       if ".down." in k or ".up." in k}

    if 0 in snap_steps:
        snap(0)
    for step in range(1, max_steps + 1):
        reps = max(1, noise_batch // n)
        x0 = tgt.repeat(reps, *([1] * (tgt.dim() - 1)))
        nb = q_sample(m.schedule, x0, generator=gen)
        if zb is None or zb.shape[0] != x0.shape[0]:
            zb = z.unsqueeze(0).expand(x0.shape[0], -1)
        pred = m.eps_hat(nb.x_t, nb.t, zb)
        loss = denoising_loss(nb.eps, pred, nb.t, m.schedule, weighting, 5.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step in snap_steps:
            snap(step)
    m.eval()
    n_params = sum(p.numel() for p in params)
    return m, snaps, secs, losses, n_params, n_wrapped


def load_snap(m, state):
    missing = m.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    assert all((".down." not in k and ".up." not in k) for k in missing.missing_keys)


# ---------------------------------------------------------------------------------------
# Shared machinery
# ---------------------------------------------------------------------------------------

def digest(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gpu_log(msg: str) -> None:
    with (REPO / "experiments" / "GPU_JOBS.log").open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def coordinate(variant, model, enc, tr, cfg, batch, dev):
    if variant == "lora":
        return torch.zeros(model.k, device=dev)
    st = B.adapt("transport_no_refine", model, enc, tr, batch, AdaptBudget(steps=0),
                 cfg.diffusion.loss_weighting)
    assert st.steps_taken == 0
    return st.z.detach()


def setup(which: str, dev):
    head_model, enc, tr, cfg, split, loader = B.setup(which)
    assert B.digest(B.CKPT).startswith("be2b86b158cf"), "headline checkpoint changed"
    return head_model, enc, tr, cfg, split, loader


# ---------------------------------------------------------------------------------------
# Selection on validation classes
# ---------------------------------------------------------------------------------------

def select(a) -> None:
    from single_instance import hold_job_lock
    hold_job_lock(WORK / "locks" / "lora_select.lock")
    dev = torch.device(a.device)
    B.DEVICE = dev
    WORK.mkdir(parents=True, exist_ok=True)
    rows_path = WORK / "lora_val_rows.jsonl"
    model, enc, tr, cfg, split, loader = setup("val", dev)
    eps = B.episodes(loader, split, "val", n=a.val_classes)
    assert len({e["fid"] for e in eps}) == a.val_classes
    assert not set(e["fid"] for e in eps) & set(split.fine_ids("test")), "test class in selection"
    done = {(r["episode"], r["variant"], r["rank"], r["lr"], r["steps"]) for r in EA.read_rows(rows_path)}
    nb = cfg.adapt.noise_batch
    for i, ep in enumerate(eps):
        if a.limit and i >= a.limit:
            break
        seed = B.SEED + 100 * i
        real = ep["batch"].tgt_query
        for variant in VARIANTS:
            z = coordinate(variant, model, enc, tr, cfg, ep["batch"], dev)
            for rank in GRID_RANK:
                for lr in GRID_LR:
                    want = [s for s in GRID_STEPS if (i, variant, rank, lr, s) not in done]
                    if not want:
                        continue
                    gen = torch.Generator(device=dev).manual_seed(seed + 1)
                    m, snaps, secs, losses, n_params, _ = lora_train(
                        model, z, ep["batch"].tgt_support, rank, lr, max(GRID_STEPS),
                        set(GRID_STEPS), nb, cfg.diffusion.loss_weighting, gen, seed + 2, dev)
                    for s in want:
                        load_snap(m, snaps[s])
                        x = B.generate(m, z, a.n_samples, seed, 50, dev)
                        mm = B.metrics(x, real)
                        append(rows_path, dict(episode=i, variant=variant, rank=rank, lr=lr, steps=s,
                                               fid=ep["fid"], cor=ep["cor"], k=ep["k"], seed=seed,
                                               sw=mm["sw"], mmd=mm["mmd"], adaptation_seconds=secs[s],
                                               train_loss_last=losses[s - 1] if s else None,
                                               trainable_params=n_params))
                    del m, snaps
            print(f"val episode {i + 1}/{len(eps)} class={ep['fid']} {ep['cor']} K={ep['k']} {variant}",
                  flush=True)
    freeze_selection(rows_path, n_expected=len(eps) if not a.limit else None)


def freeze_selection(rows_path: Path, n_expected: int | None) -> dict:
    rows = EA.read_rows(rows_path)
    out = {"selected_on": "validation only", "val_classes": sorted({r["fid"] for r in rows}),
           "criterion": "per variant and K_T, minimum mean validation pixel SW over the grid "
                        "(the A9 full fine-tuning rule)",
           "grid": dict(rank=GRID_RANK, lr=GRID_LR, steps=GRID_STEPS),
           "chosen": {}, "mean_sw_by_candidate": {}}
    for variant in VARIANTS:
        for k in (1, 5, 20):
            cand = {}
            for r in rows:
                if r["variant"] == variant and r["k"] == k:
                    cand.setdefault((r["rank"], r["lr"], r["steps"]), []).append(r["sw"])
            if n_expected is not None:
                n_ep = n_expected // 3
                bad = {c: len(v) for c, v in cand.items() if len(v) != n_ep}
                assert not bad, f"incomplete validation grid for {variant} K={k}: {bad}"
            means = {c: float(np.mean(v)) for c, v in cand.items()}
            # steps = 0 does not depend on rank or lr; ties resolve to the smaller rank/lr
            best = min(means, key=lambda c: (means[c], c[2], c[0], c[1]))
            out["chosen"][f"{variant}|{k}"] = dict(rank=best[0], lr=best[1], steps=best[2],
                                                   mean_val_sw=means[best])
            out["mean_sw_by_candidate"][f"{variant}|{k}"] = {
                f"r{c[0]}_lr{c[1]:g}_J{c[2]}": v for c, v in sorted(means.items())}
    out["validation_rows_sha256"] = digest(rows_path)
    if n_expected is not None:
        p = WORK / "lora_frozen_budget.json"
        if p.exists():
            old = json.loads(p.read_text(encoding="utf-8"))
            assert old["chosen"] == out["chosen"], "selection changed after freezing"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out["chosen"], indent=2))
    return out


# ---------------------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------------------

def test(a) -> None:
    from single_instance import hold_job_lock
    hold_job_lock(WORK / "locks" / f"lora_test{a.tag}.lock")
    from evaluation.instruments import train_class_instrument
    dev = torch.device(a.device)
    B.DEVICE = dev
    budget_path = WORK / "lora_frozen_budget.json"
    assert budget_path.exists(), "run --mode select first; the test reads only a frozen budget"
    chosen = json.loads(budget_path.read_text(encoding="utf-8"))["chosen"]
    rows_path = WORK / f"lora_test_rows{a.tag}.jsonl"
    model, enc, tr, cfg, split, loader = setup("test", dev)
    eps = B.episodes(loader, split, "test")
    archived = {r["episode"]: r for r in EA.read_rows(B.OUT / "B1_B3_test.jsonl") if r["route"] == "full_ft"}
    arch_sw = {(r["episode"], r["route"]): r["sw"] for r in EA.read_rows(B.OUT / "B1_B3_test.jsonl")}
    for i, e in enumerate(eps):
        assert archived[i]["image_ids"] == e["image_ids"], f"episode {i} differs from Table 1B"
    ft_budget = json.loads((B.EXP / "work/results/A9_cifar_full_ft.json").read_text())["frozen_budget"]
    dino = B.Dino(loader, split)
    raw = B.load_cifar100()
    cnn, cnn_meta = train_class_instrument(raw, split, "test", dev, seed=B.SEED, epochs=8)
    cnn.eval()
    head_rows = {(r["episode"], r["route"]): r for r in EA.read_rows(ARMS / "work" / "eval_rows.jsonl")
                 if r["arm"] == "headline"}

    @torch.no_grad()
    def cnn_score(x, fid):
        return float((cnn(x.to(dev)).argmax(1) == cnn_meta["fine_to_row"][fid]).float().mean())

    base = AdaptBudget(steps=cfg.adapt.steps, lr=cfg.adapt.lr, beta0=cfg.adapt.beta0,
                       noise_batch=cfg.adapt.noise_batch)
    done = {(r["episode"], r["route"]) for r in EA.read_rows(rows_path)}
    sel_eps = [e for e in range(len(eps)) if not a.limit or e < a.limit]
    for i in sel_eps:
        ep = eps[i]
        seed = B.SEED + 100 * i
        real = ep["batch"].tgt_query
        routes = ["transport", "target_only", "full_ft", "lora", "src_lora"]
        pending = [r for r in routes if (i, r) not in done]
        if not pending:
            continue
        real_dino = dino.score(real, ep["fid"])["semantic_fraction"]
        real_cnn = cnn_score(real, ep["fid"])
        for route in pending:
            torch.manual_seed(seed + 2)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed + 2)
                torch.cuda.synchronize()
            extra = {}
            if route in ("transport", "target_only", "full_ft"):
                strat = {"transport": "transport_no_refine", "target_only": "target_only",
                         "full_ft": "full_ft"}[route]
                bud = base.replace(**ft_budget[str(ep["k"])]) if route == "full_ft" else base
                t0 = time.perf_counter()
                st = B.adapt(strat, model, enc, tr, ep["batch"], bud, cfg.diffusion.loss_weighting,
                             generator=torch.Generator(device=dev).manual_seed(seed + 1))
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                secs = time.perf_counter() - t0
                gm = st.model if st.model is not None else model
                x = B.generate(gm, st.z, 96, seed, 50, dev)
                steps = st.steps_taken
                n_params = {"transport": 0, "target_only": model.k,
                            "full_ft": sum(p.numel() for p in model.parameters())}[route]
                if route == "full_ft":
                    extra = dict(lr_weights=bud.lr_weights)
                del st
            else:
                c = chosen[f"{route}|{ep['k']}"]
                z = coordinate(route, model, enc, tr, cfg, ep["batch"], dev)
                gen = torch.Generator(device=dev).manual_seed(seed + 1)
                m, snaps, secs_d, losses, n_params, n_wrapped = lora_train(
                    model, z, ep["batch"].tgt_support, c["rank"], c["lr"], c["steps"],
                    {c["steps"]}, cfg.adapt.noise_batch, cfg.diffusion.loss_weighting, gen, seed + 2, dev)
                load_snap(m, snaps[c["steps"]])
                secs, steps = secs_d[c["steps"]], c["steps"]
                x = B.generate(m, z, 96, seed, 50, dev)
                extra = dict(rank=c["rank"], lr=c["lr"], n_wrapped_layers=n_wrapped,
                             train_loss_last=losses[-1] if losses else None)
                del m, snaps
            mm = B.metrics(x, real)
            row = dict(episode=i, route=route, fid=ep["fid"], cor=ep["cor"], k=ep["k"], seed=seed,
                       steps=steps, trainable_params=n_params, adaptation_seconds=secs,
                       sw=mm["sw"], mmd=mm["mmd"], dino=dino.score(x, ep["fid"])["semantic_fraction"],
                       cnn=cnn_score(x, ep["fid"]), real_dino=real_dino, real_cnn=real_cnn,
                       n_generated=96, n_query=len(real), **extra)
            # pairing checks against the archived Table 1B rows: they raise, not warn
            if route in ("transport", "target_only", "full_ft"):
                row["archived_sw"] = arch_sw[(i, route)]
                row["archived_sw_gap"] = abs(row["sw"] - row["archived_sw"])
            if route in ("transport", "target_only"):
                assert row["archived_sw_gap"] < 1e-5, (route, i, row["archived_sw_gap"])
            if i < 9:
                torch.save(((x[:8].clamp(-1, 1) + 1) * 127.5).round().byte().cpu(),
                           WORK / f"lora_test_{i:03d}_{route}_examples.pt")
            append(rows_path, row)
        if (i, "transport") in head_rows:
            hr = head_rows[(i, "transport")]
            assert abs(hr["real_dino"] - real_dino) < 1e-9, "DINO calibration drifted"
        print(f"test {i + 1}/{len(eps)} class={ep['fid']} {ep['cor']} K={ep['k']}", flush=True)
    summarise(rows_path, a.tag)


# ---------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------

COMPARISONS = [  # (route, reference); positive favours the reference
    ("lora", "transport"), ("src_lora", "transport"), ("full_ft", "transport"),
    ("target_only", "transport"),
    ("lora", "full_ft"), ("src_lora", "full_ft"), ("src_lora", "lora"),
    ("lora", "target_only"), ("src_lora", "target_only"),
    ("full_ft", "lora"), ("full_ft", "src_lora"),
]


def summarise(rows_path: Path, tag: str = "") -> dict:
    rows = EA.read_rows(rows_path)
    key = {(r["episode"], r["route"]): r for r in rows}
    n_cls = len({r["fid"] for r in rows})
    idx = np.random.default_rng(20261020).integers(0, n_cls, size=(10000, n_cls))
    out = {"means": {}, "paired": {}, "cost": {},
           "note": "paired effect = route - reference for SW/MMD, reference - route for DINO/CNN; "
                   "positive favours the reference. Class-cluster bootstrap, 10,000 resamples, "
                   "seed 20261020."}
    metrics = EA.LOWER_BETTER + EA.HIGHER_BETTER
    for slice_k in (1, 5, 20, "pooled"):
        sel = [r for r in rows if slice_k == "pooled" or r["k"] == slice_k]
        for route in sorted({r["route"] for r in sel}):
            for m in metrics + ("real_dino", "real_cnn", "steps", "adaptation_seconds"):
                by = {}
                for r in sel:
                    if r["route"] == route:
                        by.setdefault(r["fid"], []).append(r[m])
                out["means"][f"{route}|K={slice_k}|{m}"] = EA.class_boot(by, idx)
        for route, ref in COMPARISONS:
            for m in metrics:
                by = {}
                for r in sel:
                    if r["route"] != route or (r["episode"], ref) not in key:
                        continue
                    o = key[(r["episode"], ref)]
                    d = r[m] - o[m] if m in EA.LOWER_BETTER else o[m] - r[m]
                    by.setdefault(r["fid"], []).append(d)
                if by:
                    out["paired"][f"{route} vs {ref}|K={slice_k}|{m}"] = EA.class_boot(by, idx)
    for route in sorted({r["route"] for r in rows}):
        for k in (1, 5, 20):
            rr = [r for r in rows if r["route"] == route and r["k"] == k]
            if rr:
                out["cost"][f"{route}|K={k}"] = dict(
                    trainable_params=sorted({r["trainable_params"] for r in rr}),
                    updates=sorted({r["steps"] for r in rr}),
                    mean_adaptation_seconds=float(np.mean([r["adaptation_seconds"] for r in rr])),
                    n_episodes=len(rr))
    ft = [r for r in rows if r["route"] == "full_ft"]
    if ft:
        out["full_ft_regeneration"] = dict(n=len(ft), max_abs_sw_gap=max(r["archived_sw_gap"] for r in ft),
                                           mean_abs_sw_gap=float(np.mean([r["archived_sw_gap"] for r in ft])))
    (WORK / f"lora_test_summary{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------------
# Smoke checks (one validation episode): they raise on failure
# ---------------------------------------------------------------------------------------

def smoke(a) -> None:
    dev = torch.device(a.device)
    B.DEVICE = dev
    model, enc, tr, cfg, split, loader = setup("val", dev)
    ep = B.episodes(loader, split, "val", n=1)[1]             # K_T = 5
    seed = B.SEED + 100
    nb, w = cfg.adapt.noise_batch, cfg.diffusion.loss_weighting
    z = coordinate("src_lora", model, enc, tr, cfg, ep["batch"], dev)
    # 1. zero adapters reproduce the frozen model exactly
    m, params, n_wrapped = attach_lora(model, 4)
    x0 = B.generate(model, z, 16, seed, 50, dev)
    x1 = B.generate(m, z, 16, seed, 50, dev)
    assert torch.equal(x0, x1), float((x0 - x1).abs().max())
    print(f"check 1: zero-initialised adapters reproduce transport bit for bit "
          f"({n_wrapped} layers wrapped, {sum(p.numel() for p in params)} adapter weights)")
    # 2. a snapshot at step 25 of a 100-step run equals a separate 25-step run
    g1 = torch.Generator(device=dev).manual_seed(seed + 1)
    ma, sa, *_ = lora_train(model, z, ep["batch"].tgt_support, 4, 1e-3, 100, {25, 100}, nb, w, g1, seed + 2, dev)
    g2 = torch.Generator(device=dev).manual_seed(seed + 1)
    mb, sb, *_ = lora_train(model, z, ep["batch"].tgt_support, 4, 1e-3, 25, {25}, nb, w, g2, seed + 2, dev)
    g3 = torch.Generator(device=dev).manual_seed(seed + 1)
    mc, sc, *_ = lora_train(model, z, ep["batch"].tgt_support, 4, 1e-3, 25, {25}, nb, w, g3, seed + 2, dev)
    # cuDNN backward is not deterministic here, so two identical separate runs already
    # differ by ~3e-5; the nested snapshot must sit within that run-to-run floor.
    d_nested = max(float((sa[25][kk] - sb[25][kk]).abs().max()) for kk in sb[25])
    d_floor = max(float((sc[25][kk] - sb[25][kk]).abs().max()) for kk in sb[25])
    assert d_nested <= max(3 * d_floor, 1e-6) and d_nested < 1e-3, (d_nested, d_floor)
    print(f"check 2: nested snapshots equal separate runs up to GPU nondeterminism "
          f"(max |diff| {d_nested:.1e}; identical separate runs {d_floor:.1e})")
    # 3. training moves only adapters, and the frozen model is untouched
    before = {k: v.clone() for k, v in model.state_dict().items()}
    load_snap(ma, sa[100])
    ref = dict(ma.named_parameters())
    for k, v in model.state_dict().items():
        assert torch.equal(before[k], v), k
    moved = [k for k in sa[100] if ".up." in k and float(sa[100][k].abs().sum()) > 0]
    assert moved, "no adapter moved"
    for n_, p in ref.items():
        if ".down." in n_ or ".up." in n_:
            continue
        base_name = n_.replace(".base.", ".")
        assert torch.equal(p, before[base_name]), n_
    print("check 3: only adapter weights change; the headline model is untouched")
    # 4. adapters are counted where expected
    names = [n_ for n_, _ in ma.named_modules() if isinstance(_, (LoRAConv2d, LoRALinear))]
    assert "base_head" in names and not any(n_.startswith("basis_head") for n_ in names)
    print(f"check 4: {len(names)} wrapped layers, base head included, basis head excluded")
    print("smoke passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("smoke", "select", "test", "summarise"), required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--val-classes", type=int, default=VAL_CLASSES)
    ap.add_argument("--n-samples", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="first N episodes only (smoke runs)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"smoke": smoke, "select": select, "test": test,
     "summarise": lambda a: print(json.dumps(summarise(WORK / f"lora_test_rows{a.tag}.jsonl", a.tag)["cost"], indent=1))}[a.mode](a)


if __name__ == "__main__":
    main()

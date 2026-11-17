"""ICLR 2027 rebuttal, external baselines: official FSDM (Giannone et al. 2022) on CIFAR-100.

Code: the authors' repository georgosgeorgos/few-shot-diffusion-models @ 8bba697, cloned to
<repo>/..\\external_baselines\\few-shot-diffusion-models and imported
unmodified: model.VFSDDPM (ViT set encoder + FiLM-conditioned improved-DDPM U-Net), its
GaussianDiffusion / SpacedDiffusion, losses, schedule sampler and EMA helper.
Run with this folder's .venv_ext (torch 2.11.0+cu128 reused read-only from the project venv,
plus einops 0.8.1). `wandb` is imported only by the repository's logger, which this driver
does not use; it is replaced in sys.modules by an empty stub (no file is patched).

Hyperparameters: script/main.sh, configuration vfsddpm_cifar100_vit_film_mean_sigma, with
the main.py defaults it does not override:
    image 32, 3 channels, num_channels 64, num_res_blocks 2, attention at 16 and 8, 4 heads,
    scale-shift norm, dropout 0.2, learn_sigma (hybrid loss), 1000 linear-schedule steps,
    context 256, encoder ViT (patch 8, dim 256, depth 6, 12 heads), mode_conditioning film,
    pool mean, mode_context deterministic, sample_size 5 (sets of 6, leave-one-out),
    AdamW lr 1e-4 weight decay 0, batch 32 sets, uniform t sampler, EMA 0.995 updated every
    10 steps after step 2000 (TrainLoop.run_step), 100k iterations (README), seed 0.
Sampling: official sample_conditional.py: context from the support set with the encoder's
timestep input set to zero, ancestral sampling on 250 respaced steps, clip_denoised.

Protocol (our split, training classes only). Concepts are (class, domain) pairs over the 60
training classes of cifar100_domainshift_c3.json: the clean domain uses each class's source
pool (350 images), and each corruption (gaussian blur, gaussian noise, contrast; severity 3,
the engine's apply_corruption with the same image-ID noise stream) uses the class's target
pool (250 images). These are exactly the images Meta-Diff's meta-training can see in each
domain. No validation or test class enters training.
Deviation from the repository: sets are re-drawn within each concept every epoch (the
repository partitions each class into fixed sets once, at start-up).
"""
from __future__ import annotations
import os

import argparse
import copy
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FSDM = Path(os.environ.get("FSDM_REPO", str(REPO.parents[0] / "external_baselines" / "few-shot-diffusion-models")))
ENGINE = REPO / "experiments" / "linear_transport_replacement_2026-09-24" / "engines" / "current"
WORK = HERE / "work" / "fsdm"
FSDM_COMMIT = "8bba697caa39d208b471e46e05daf5cc176f0c37"

sys.modules.setdefault("wandb", types.ModuleType("wandb"))     # logger-only dependency, unused
sys.path.insert(0, str(FSDM))

import torch                                                     # noqa: E402
from model import VFSDDPM                                        # noqa: E402  (official)
from model.set_diffusion.nn import update_ema                    # noqa: E402  (official)
from model.set_diffusion.resample import create_named_schedule_sampler  # noqa: E402
from model.set_diffusion.script_util import model_and_diffusion_defaults  # noqa: E402

OFFICIAL = dict(  # main.py defaults updated by script/main.sh for vfsddpm_cifar100_vit_film_mean_sigma
    model="vfsddpm", dataset="cifar100", image_size=32, sample_size=5, patch_size=8, hdim=256,
    in_channels=3, encoder_mode="vit", pool="mean", context_channels=256,
    mode_context="deterministic", mode_conditioning="film", augment=False, device="cuda",
    schedule_sampler="uniform", num_classes=1, lr=1e-4, weight_decay=0.0, lr_anneal_steps=0,
    batch_size=32, batch_size_eval=64, microbatch=-1, ema_rate="0.995", use_fp16=False,
    clip_denoised=True, use_ddim=False,
)
OFFICIAL_MODEL = dict(num_channels=64, num_res_blocks=2, dropout=0.2, learn_sigma=True,
                      diffusion_steps=1000, noise_schedule="linear")


def fsdm_args(respacing: str = "", device: str = "cuda") -> argparse.Namespace:
    d = dict(OFFICIAL)
    d.update(model_and_diffusion_defaults())
    d.update(OFFICIAL_MODEL)
    d["timestep_respacing"] = respacing
    d["device"] = device
    return argparse.Namespace(**d)


def set_seed(s: int) -> None:          # utils.util.set_seed of the repository
    import random
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed(s)
    random.seed(s)


# ---------------------------------------------------------------------------------------
# Data: (class, domain) concepts from our split
# ---------------------------------------------------------------------------------------

def _engine():
    if str(ENGINE) not in sys.path:
        sys.path.append(str(ENGINE))
    from domains.cifar100 import load_cifar100
    from domains.corruptions import apply_corruption
    from episodes.domainshift import load_domainshift
    return load_cifar100, apply_corruption, load_domainshift


def build_concepts(which: str, dev) -> tuple[list[torch.Tensor], list[dict]]:
    """Per concept, a float tensor (n, 3, 32, 32) in [-1, 1] on `dev`."""
    load_cifar100, apply_corruption, load_domainshift = _engine()
    split = load_domainshift(str(ENGINE / "artifacts" / "cifar100_domainshift_c3.json"))
    raw = load_cifar100()
    imgs = torch.from_numpy(np.ascontiguousarray(raw.images))
    fids = split.fine_ids(which)
    if which == "train":
        assert not set(fids) & set(split.fine_ids("test")) and not set(fids) & set(split.fine_ids("val"))
    concepts, meta = [], []
    for fid in fids:
        cs = split.classes[fid]
        src = np.concatenate([cs.src_support, cs.src_query]).astype(np.int64)
        tgt = np.concatenate([cs.tgt_support_reserve, cs.tgt_query]).astype(np.int64)
        assert len(src) == 350 and len(tgt) == 250 and not set(src) & set(tgt)
        for dom, ids in [("clean", src)] + [(c, tgt) for c in split.config.corruptions]:
            x = imgs[torch.from_numpy(ids)].to(dev).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
            if dom != "clean":
                x = apply_corruption(x, dom, split.config.severity, torch.from_numpy(ids).to(dev))
            concepts.append(x.contiguous())
            meta.append(dict(fid=int(fid), domain=dom, n=len(ids)))
    return concepts, meta


class ConceptSets:
    """Sets of `size` images from one concept; re-partitioned every epoch."""

    def __init__(self, concepts, size: int, batch: int, seed: int):
        self.c, self.size, self.batch = concepts, size, batch
        self.rng = np.random.default_rng(seed)
        self.epoch, self._queue = 0, []

    def _refill(self):
        sets = []
        for ci, x in enumerate(self.c):
            perm = self.rng.permutation(len(x))
            for j in range(0, len(x) - self.size + 1, self.size):
                sets.append((ci, perm[j:j + self.size]))
        order = self.rng.permutation(len(sets))
        self._queue = [sets[o] for o in order]
        self.epoch += 1

    def next(self) -> torch.Tensor:
        if len(self._queue) < self.batch:
            self._refill()
        take, self._queue = self._queue[:self.batch], self._queue[self.batch:]
        return torch.stack([self.c[ci][torch.as_tensor(ix, device=self.c[ci].device)] for ci, ix in take])


# ---------------------------------------------------------------------------------------
# Training (TrainLoop.forward_backward / run_step, without its logger and blob I/O)
# ---------------------------------------------------------------------------------------

def train(a) -> None:
    from single_instance import hold_job_lock
    hold_job_lock(WORK / "locks" / "fsdm_train.lock")
    dev = torch.device(a.device)
    set_seed(0)
    WORK.mkdir(parents=True, exist_ok=True)
    args = fsdm_args("", a.device)
    model = VFSDDPM(args).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    sampler = create_named_schedule_sampler(args.schedule_sampler, model.diffusion)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = [p.detach().clone() for p in model.parameters()]
    # Concepts are built on `dev` (the corruption noise stream is device-specific and must match
    # the images Meta-Diff trained on), then held in host memory; each batch is moved to `dev`.
    concepts, meta = build_concepts("train", dev)
    concepts = [c.cpu().pin_memory() if dev.type == "cuda" else c.cpu() for c in concepts]
    data = ConceptSets(concepts, args.sample_size + 1, args.batch_size, seed=0)
    val_c, _ = build_concepts("val", dev)
    g = torch.Generator(device=dev).manual_seed(1234)               # fixed validation probe
    vrng = np.random.default_rng(1234)
    probe = torch.stack([val_c[i][torch.as_tensor(vrng.choice(len(val_c[i]), 6, replace=False), device=dev)]
                         for i in vrng.choice(len(val_c), 64, replace=False)])
    probe_t = torch.randint(0, 1000, (64,), device=dev, generator=g).repeat_interleave(6)
    probe_noise = torch.randn(probe.view(-1, 3, 32, 32).shape, device=dev, generator=g)
    del val_c
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    assert args.batch_size % a.micro_sets == 0, "micro-batch must divide the 32-set batch"

    @torch.no_grad()
    def probe_loss(params) -> float:
        saved = [p.detach().clone() for p in model.parameters()]
        for p, q in zip(model.parameters(), params):
            p.copy_(q)
        model.eval()
        torch.manual_seed(0)
        tot = []
        for j in range(0, 64, 16):
            sl = slice(j * 6, (j + 16) * 6)
            # VFSDDPM.forward draws its own noise; reproduce it with a fixed noise via training_losses
            batch = probe[j:j + 16]
            c_list = []
            for i in range(6):
                ix = torch.LongTensor([k for k in range(6) if k != i])
                c_list.append(model.forward_c(batch[:, ix], probe_t[sl])["c"].unsqueeze(1))
            c = torch.cat(c_list, 1).view(-1, c_list[0].size(-1))
            out = model.diffusion.training_losses(model.generative_model, batch.view(-1, 3, 32, 32),
                                                  probe_t[sl], c, noise=probe_noise[sl])
            tot.append(out["mse"].mean().item())
        for p, q in zip(model.parameters(), saved):
            p.copy_(q)
        model.train()
        return float(np.mean(tot))

    log_path = WORK / "train_log.jsonl"
    start = 0
    ck = sorted(WORK.glob("fsdm_step*.pt"))
    if ck and a.resume:
        sd = torch.load(ck[-1], map_location=dev, weights_only=False)
        model.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"])
        for p, q in zip(ema, sd["ema"]):
            p.copy_(q)
        data.rng = np.random.default_rng(sd["step"])
        start = sd["step"]
        torch.manual_seed(start)
        print(f"resumed at step {start}")
    model.train()
    t0, run_loss = time.time(), []
    for step in range(start, a.steps):
        full = data.next().to(dev, non_blocking=True)                # (32, 6, 3, 32, 32)
        BS, ns = full.shape[:2]
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        # Gradient accumulation over chunks of `micro_sets` sets (memory only). Every layer of
        # VFSDDPM normalises per sample (GroupNorm, LayerNorm), so the summed chunk losses equal
        # TrainLoop's (losses*weights).view(bs, ns).sum(-1).mean() / ns over the 32 sets.
        for j in range(0, BS, a.micro_sets):
            batch = full[j:j + a.micro_sets]
            bs = batch.shape[0]
            t, weights = sampler.sample(bs, dev)
            t = torch.repeat_interleave(t, ns, dim=0)
            weights = torch.repeat_interleave(weights, ns, dim=0)
            losses = model(batch, t)
            loss = (losses["loss"] * weights).view(bs, ns).sum(-1).sum() / (BS * ns)
            loss.backward()
            step_loss += float(loss.detach())
        opt.step()
        if step > 2000 and step % 10 == 0:                           # TrainLoop.run_step
            update_ema(ema, list(model.parameters()), rate=0.995)
        run_loss.append(step_loss)
        if (step + 1) % a.log_every == 0 or step + 1 == start + 20:   # early row: memory and speed
            row = dict(step=step + 1, train_loss=float(np.mean(run_loss)), epoch=data.epoch,
                       sec_per_step=(time.time() - t0) / len(run_loss), micro_sets=a.micro_sets)
            if dev.type == "cuda":
                row["max_mem_reserved_gib"] = torch.cuda.max_memory_reserved(dev) / 2 ** 30
            if (step + 1) % a.probe_every == 0:
                row["probe_mse_raw"] = probe_loss(list(model.parameters()))
                row["probe_mse_ema"] = probe_loss(ema)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            t0, run_loss = time.time(), []
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            torch.save(dict(model=model.state_dict(), ema=ema, opt=opt.state_dict(), step=step + 1,
                            n_params=n_params, concepts=meta, fsdm_commit=FSDM_COMMIT,
                            args=vars(args)), WORK / f"fsdm_step{step + 1:06d}.pt")


def smoke(a) -> None:
    """A few steps on the device; asserts shapes, loss finiteness and that the official
    model accepts sets of 1, 5 and 20 at sampling."""
    dev = torch.device(a.device)
    set_seed(0)
    args = fsdm_args("", a.device)
    args.batch_size = 4
    model = VFSDDPM(args).to(dev)
    print("parameters", sum(p.numel() for p in model.parameters()))
    concepts, meta = build_concepts("train", dev)
    assert len(concepts) == 240 and sum(m["n"] for m in meta) == 60 * 1100
    data = ConceptSets(concepts, 6, 4, seed=0)
    sampler = create_named_schedule_sampler("uniform", model.diffusion)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    t0 = time.time()
    for _ in range(3):
        batch = data.next()
        assert batch.shape == (4, 6, 3, 32, 32) and batch.min() >= -1.5
        t, w = sampler.sample(4, dev)
        t = torch.repeat_interleave(t, 6); w = torch.repeat_interleave(w, 6)
        losses = model(batch, t)
        loss = (losses["loss"] * w).view(4, 6).sum(-1).mean() / 6
        assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"3 steps ok, {(time.time() - t0) / 3:.2f}s/step at batch 4, loss {float(loss):.3f}")

    # Gradient accumulation over chunks of sets equals the full-batch gradient (dropout off,
    # fixed t and noise; VFSDDPM.forward with the noise passed explicitly).
    def fixed_noise_loss(xb, tb, nz, BS):
        b, n = xb.shape[:2]
        cl = []
        for i in range(n):
            ix = torch.LongTensor([k for k in range(n) if k != i])
            cl.append(model.forward_c(xb[:, ix], tb)["c"].unsqueeze(1))
        c = torch.cat(cl, 1).view(-1, cl[0].size(-1))
        out = model.diffusion.training_losses(model.generative_model, xb.reshape(-1, 3, 32, 32), tb, c, noise=nz)
        return out["loss"].view(b, n).sum(-1).sum() / (BS * n)

    model.eval()
    xb = torch.stack([data.next() for _ in range(2)]).view(8, 6, 3, 32, 32)
    tb = torch.randint(0, 1000, (8,), generator=torch.Generator().manual_seed(7)).to(dev).repeat_interleave(6)
    nz = torch.randn(48, 3, 32, 32, generator=torch.Generator().manual_seed(8)).to(dev)
    model.zero_grad(set_to_none=True)
    fixed_noise_loss(xb, tb, nz, 8).backward()
    g_full = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)
    for j in (0, 4):
        fixed_noise_loss(xb[j:j + 4], tb[j * 6:(j + 4) * 6], nz[j * 6:(j + 4) * 6], 8).backward()
    g_acc = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    assert len(g_full) == len(g_acc) == sum(1 for _ in model.parameters())
    rel = max(float((a_ - b_).abs().max()) for a_, b_ in zip(g_full, g_acc)) / max(float(a_.abs().max()) for a_ in g_full)
    assert rel < 1e-4, f"accumulated gradient differs from the full-batch gradient: {rel:.2e}"
    print(f"micro-batch accumulation equals the full-batch gradient: max rel diff {rel:.1e}")
    model.train()
    sargs = fsdm_args("10", a.device)
    smodel = VFSDDPM(sargs).to(dev)
    smodel.load_state_dict(model.state_dict())
    smodel.eval()
    for k in (1, 5, 20):
        with torch.no_grad():
            c = smodel.sample_conditional(concepts[1][:k].unsqueeze(0), k)["c"]
            assert c.shape == (1, 256), c.shape
            x = smodel.diffusion.p_sample_loop(smodel.generative_model, (4, 3, 32, 32),
                                               c=c.repeat(4, 1), clip_denoised=True)
        assert x.shape == (4, 3, 32, 32) and torch.isfinite(x).all()
    print("sampling with sets of 1, 5 and 20: ok")


# ---------------------------------------------------------------------------------------
# Test on the 180 Table 1B episodes, and the clean 5-shot protocol check
# ---------------------------------------------------------------------------------------

def load_fsdm(path: Path, dev, respacing: str = "250"):
    sd = torch.load(path, map_location=dev, weights_only=False)
    assert sd["fsdm_commit"] == FSDM_COMMIT
    model = VFSDDPM(fsdm_args(respacing, str(dev))).to(dev)
    model.load_state_dict(sd["model"])
    with torch.no_grad():                                         # EMA weights, as sample_conditional.sh
        for p, q in zip(model.parameters(), sd["ema"]):
            p.copy_(q)
    model.eval()
    return model, sd


@torch.no_grad()
def fsdm_sample(model, support: torch.Tensor, n: int, seed: int, dev) -> torch.Tensor:
    """sample_conditional.py: c from the support set (encoder timestep input zero), repeated
    for every sample, ancestral sampling on the respaced chain, clip_denoised=True."""
    c = model.sample_conditional(support.unsqueeze(0), support.shape[0])["c"]
    c = c.repeat(n, 1)
    noise = torch.randn((n, 3, 32, 32), device=dev, generator=torch.Generator(device=dev).manual_seed(seed))
    torch.manual_seed(seed + 2)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed + 2)
    return model.diffusion.p_sample_loop(model.generative_model, (n, 3, 32, 32), c=c, noise=noise,
                                         clip_denoised=True)


# Official 100k-step training (decided 2026-11-12, replacing an earlier 50k cap).
# Late-checkpoint candidates, fixed before any test result; the deadline fallback passes only
# the ones reached (--select-steps).
SELECT_STEPS = (60_000, 70_000, 80_000, 90_000, 100_000)
SELECT_K = 5


def select(a) -> None:
    """Training length on validation classes only: among the candidate checkpoints, the one with
    the lowest mean validation pixel SW (the CIFAR protocol's rule, as for the LoRA budgets) at
    K_T = 5 on the first 4 validation classes x 3 corruptions (12 episodes), 96 samples each,
    the official sampler, seed 4321 + 100 i over the validation episode list (as lora_cifar)."""
    from single_instance import hold_job_lock
    hold_job_lock(WORK / "locks" / "fsdm_select.lock")
    frozen = WORK / "fsdm_frozen_ckpt.json"
    assert not frozen.exists(), f"already frozen: {frozen}"
    global SELECT_STEPS
    if a.select_steps:
        steps = tuple(int(s) for s in a.select_steps.split(","))
        assert set(steps) <= set(SELECT_STEPS) and steps, f"candidates must come from {SELECT_STEPS}"
        SELECT_STEPS = steps
    dev = torch.device(a.device)
    lc = importlib.util.spec_from_file_location("lora_cifar_ro", HERE / "lora_cifar.py")
    L = importlib.util.module_from_spec(lc)
    lc.loader.exec_module(L)
    B, EA = L.B, L.EA
    B.DEVICE = dev
    head, enc, tr, cfg, split, loader = L.setup("val", dev)
    eps = [(i, e) for i, e in enumerate(B.episodes(loader, split, "val", n=L.VAL_CLASSES)) if e["k"] == SELECT_K]
    assert len(eps) == 3 * L.VAL_CLASSES
    assert not {e["fid"] for _, e in eps} & set(split.fine_ids("test")), "a test class in validation"
    rows_path = WORK / "fsdm_val_rows.jsonl"
    done = {(r["ckpt_step"], r["episode"]) for r in EA.read_rows(rows_path)}
    for step in SELECT_STEPS:
        model = None
        for i, ep in eps:
            if (step, i) in done:
                continue
            if model is None:
                model, _ = load_fsdm(WORK / f"fsdm_step{step:06d}.pt", dev)
            seed = B.SEED + 100 * i
            x = fsdm_sample(model, ep["batch"].tgt_support, 96, seed, dev)
            mm = B.metrics(x, ep["batch"].tgt_query)
            with rows_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(ckpt_step=step, episode=i, fid=ep["fid"], cor=ep["cor"], k=ep["k"],
                                        seed=seed, sw=mm["sw"], mmd=mm["mmd"])) + "\n")
        print(f"select: step {step} done", flush=True)
    rows = EA.read_rows(rows_path)
    means = {}
    for step in SELECT_STEPS:
        v = [r["sw"] for r in rows if r["ckpt_step"] == step]
        assert len(v) == len(eps), (step, len(v))
        means[str(step)] = float(np.mean(v))
    best = min(SELECT_STEPS, key=lambda s: (means[str(s)], s))
    frozen.write_text(json.dumps(dict(chosen_step=best, mean_val_pixel_sw=means, candidates=SELECT_STEPS,
                                      K_T=SELECT_K, n_val_episodes=len(eps), val_classes=L.VAL_CLASSES,
                                      rule="lowest mean validation pixel SW (ties: fewer steps)",
                                      budget="official 100k steps (user decision 2026-11-12); candidates "
                                             "60k-100k fixed before any test result; fewer candidates "
                                             "only under the 15 Nov deadline fallback"),
                                 indent=1), encoding="utf-8")
    print(json.dumps(dict(chosen_step=best, means=means)))


def test(a) -> None:
    from single_instance import hold_job_lock
    hold_job_lock(WORK / "locks" / f"fsdm_test{a.tag}.lock")
    dev = torch.device(a.device)
    ckpt = WORK / f"fsdm_step{a.ckpt_step:06d}.pt"
    model, sd = load_fsdm(ckpt, dev)
    lc = importlib.util.spec_from_file_location("lora_cifar_ro", HERE / "lora_cifar.py")
    L = importlib.util.module_from_spec(lc)
    lc.loader.exec_module(L)                     # brings B (frozen evaluation module) and EA
    B, EA = L.B, L.EA
    B.DEVICE = dev
    from evaluation.instruments import train_class_instrument
    head, enc, tr, cfg, split, loader = L.setup("test", dev)
    eps = B.episodes(loader, split, "test")
    archived = {r["episode"]: r for r in EA.read_rows(B.OUT / "B1_B3_test.jsonl") if r["route"] == "transport"}
    for i, e in enumerate(eps):
        assert archived[i]["image_ids"] == e["image_ids"], f"episode {i} differs from Table 1B"
    dino = B.Dino(loader, split)
    raw = B.load_cifar100()
    cnn, cnn_meta = train_class_instrument(raw, split, "test", dev, seed=B.SEED, epochs=8)
    cnn.eval()

    @torch.no_grad()
    def cnn_score(x, fid):
        return float((cnn(x.to(dev)).argmax(1) == cnn_meta["fine_to_row"][fid]).float().mean())

    rows_path = WORK / f"fsdm_test_rows{a.tag}.jsonl"
    done = {(r["episode"], r["route"]) for r in EA.read_rows(rows_path)}
    n_params = sum(p.numel() for p in model.parameters())
    for i, ep in enumerate(eps):
        if a.limit and i >= a.limit:
            break
        seed = B.SEED + 100 * i
        real = ep["batch"].tgt_query
        pending = [r for r in ("transport", "fsdm") if (i, r) not in done]
        if not pending:
            continue
        real_dino = dino.score(real, ep["fid"])["semantic_fraction"]
        real_cnn = cnn_score(real, ep["fid"])
        for route in pending:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if route == "transport":
                st = B.adapt("transport_no_refine", head, enc, tr, ep["batch"], L.AdaptBudget(steps=0),
                             cfg.diffusion.loss_weighting)
                x = B.generate(head, st.z, 96, seed, 50, dev)
                info = dict(target_images_used=0, sampler="DDIM-50", trainable_params_at_test=0)
            else:
                x = fsdm_sample(model, ep["batch"].tgt_support, 96, seed, dev)
                info = dict(target_images_used=int(ep["k"]), sampler="ancestral, 250 respaced steps",
                            trainable_params_at_test=0, fsdm_params=n_params, ckpt_step=sd["step"])
            if dev.type == "cuda":
                torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            mm = B.metrics(x, real)
            row = dict(episode=i, route=route, fid=ep["fid"], cor=ep["cor"], k=ep["k"], seed=seed,
                       sw=mm["sw"], mmd=mm["mmd"], dino=dino.score(x, ep["fid"])["semantic_fraction"],
                       cnn=cnn_score(x, ep["fid"]), real_dino=real_dino, real_cnn=real_cnn,
                       generation_seconds=secs, n_generated=96, n_query=len(real), **info)
            if route == "transport":
                row["archived_sw_gap"] = abs(row["sw"] - archived[i]["sw"])
                assert row["archived_sw_gap"] < 1e-5, (i, row["archived_sw_gap"])
            if i < 9:
                torch.save(((x[:8].clamp(-1, 1) + 1) * 127.5).round().byte().cpu(),
                           WORK / f"fsdm_test_{i:03d}_{route}_examples.pt")
            with rows_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        print(f"test {i + 1}/{len(eps)} class={ep['fid']} {ep['cor']} K={ep['k']}", flush=True)
    summarise(rows_path, EA, a.tag)


def summarise(rows_path: Path, EA, tag: str = "") -> dict:
    rows = EA.read_rows(rows_path)
    key = {(r["episode"], r["route"]): r for r in rows}
    n_cls = len({r["fid"] for r in rows})
    idx = np.random.default_rng(20261020).integers(0, n_cls, size=(10000, n_cls))
    out = {"means": {}, "paired": {},
           "note": "paired effect = fsdm - transport for SW/MMD, transport - fsdm for DINO/CNN; "
                   "positive favours zero-target transport. Class-cluster bootstrap, 10,000 "
                   "resamples, seed 20261020. FSDM uses K_T target images; transport uses none."}
    for slice_k in (1, 5, 20, "pooled"):
        sel = [r for r in rows if slice_k == "pooled" or r["k"] == slice_k]
        for route in sorted({r["route"] for r in sel}):
            for m in ("sw", "mmd", "dino", "cnn", "real_dino", "real_cnn", "generation_seconds"):
                by = {}
                for r in sel:
                    if r["route"] == route:
                        by.setdefault(r["fid"], []).append(r[m])
                out["means"][f"{route}|K={slice_k}|{m}"] = EA.class_boot(by, idx)
        for m in ("sw", "mmd", "dino", "cnn"):
            by = {}
            for r in sel:
                if r["route"] == "fsdm" and (r["episode"], "transport") in key:
                    o = key[(r["episode"], "transport")]
                    by.setdefault(r["fid"], []).append(r[m] - o[m] if m in ("sw", "mmd") else o[m] - r[m])
            if by:
                out["paired"][f"fsdm vs transport|K={slice_k}|{m}"] = EA.class_boot(by, idx)
    (WORK / f"fsdm_test_summary{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("smoke", "train", "select", "test"), required=True)
    ap.add_argument("--ckpt-step", type=int, default=100_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--select-steps", default="",
                    help="select: comma-separated subset of SELECT_STEPS (deadline fallback only)")
    ap.add_argument("--micro-sets", type=int, default=8,
                    help="sets per forward/backward chunk; gradients are accumulated to the 32-set batch")
    a = ap.parse_args()
    {"smoke": smoke, "train": train, "select": select, "test": test}[a.mode](a)


if __name__ == "__main__":
    main()

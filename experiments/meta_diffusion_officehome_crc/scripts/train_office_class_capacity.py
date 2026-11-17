"""Office Priority-6 class-embedding capacity control, isolated from Meta-Diff runs.

The FiLM U-Net, 64px resolution, k=16, 50k updates, AdamW settings, EMA,
cosine diffusion schedule and 64 stochastic observations/update match the
compliant Office run. Only the planned conditioning source changes: a learned
embedding for each of the 45 *training* Clipart classes replaces encoder and
transport. Twenty Clipart images/class are kept out of this control's training
and are used only for its same-class evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(Path(__file__).resolve().parent)]

from config.base_config import BaseConfig
from diffusion.forward import q_sample
from diffusion.sampler import ddim_sample, make_eps_fn
from episodes.officehome import OfficeHomeLoader, load_officehome_split
from training.loop import EMA, build
from run_office_priority_diagnostics import class_pools, ci
from semantic_repair_common import DevelopmentLoader, Instruments, MANIFEST, BASE, sha256, write_json

DEVICE = torch.device("cuda")
DEFAULT_OUT = REPO / "experiments/meta_diffusion_officehome_crc/officehome/class_capacity_v1"


def config_from_base():
    saved = torch.load(BASE, map_location="cpu", weights_only=False)["config"]
    cfg = BaseConfig()
    for section in ("model", "diffusion", "train"):
        obj = getattr(cfg, section)
        for key, value in saved[section].items():
            setattr(obj, key, value)
    if cfg.model.score_model != "film" or cfg.model.k != 16 or cfg.model.backbone_kwargs["image_size"] != 64:
        raise ValueError("Base checkpoint is not the planned Office 64px FiLM model")
    if cfg.train.steps != 50000 or cfg.train.grad_accum_steps != 2:
        raise ValueError("Base checkpoint is not the compliant 50k/effective64 run")
    return cfg


def save(path, step, model, embedding, optimizer, ema, rng, loader, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(step=step, model=model.state_dict(), embedding=embedding.state_dict(),
                   optimizer=optimizer.state_dict(), ema=ema.shadow,
                   torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                   numpy_rng=rng.bit_generator.state, loader_rng=loader.rng.bit_generator.state,
                   config=config)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train(args, out, cfg, split):
    torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
    rng = np.random.default_rng(12345)
    loader = DevelopmentLoader(split, "train", DEVICE, 64, 12345)
    pools = class_pools(split, loader, "train")
    classes = list(pools)
    model, _, _ = build(cfg, DEVICE)
    embedding = nn.Embedding(len(classes), 16).to(DEVICE)
    modules = [model, embedding]
    params = [p for m in modules for p in m.parameters()]
    optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    ema = EMA(modules, cfg.train.ema_decay)
    settings = dict(base_checkpoint=str(BASE), base_sha256=sha256(BASE), manifest_sha256=sha256(MANIFEST),
                    training_split="train Clipart only", classes=classes, holdout_per_class=20,
                    architecture=cfg.model.backbone_kwargs, k=16, steps=cfg.train.steps,
                    learning_rate=cfg.train.lr, weight_decay=cfg.train.weight_decay,
                    warmup_steps=cfg.train.warmup_steps, grad_clip=cfg.train.grad_clip,
                    ema_decay=cfg.train.ema_decay, diffusion_n_steps=cfg.diffusion.n_steps,
                    diffusion_schedule=cfg.diffusion.schedule, loss_weighting=cfg.diffusion.loss_weighting,
                    microbatches=2, observations_per_microbatch=32,
                    effective_diffusion_observations=64,
                    model_parameters=sum(p.numel() for p in model.parameters()),
                    embedding_parameters=sum(p.numel() for p in embedding.parameters()),
                    note="New diagnostic model from random initialization; no set encoder or transport")
    settings = json.loads(json.dumps(settings))  # canonicalize tuple/list fields for safe resume
    cp = out / "settings.json"
    if cp.exists() and json.loads(cp.read_text(encoding="utf-8")) != settings:
        raise ValueError("Existing class-control settings mismatch")
    if not cp.exists(): write_json(cp, settings)
    checkpoints = out / "checkpoints"
    existing = sorted(checkpoints.glob("step*.pt"), key=lambda p: int(p.stem[4:])) if checkpoints.exists() else []
    start_step = 0
    if existing:
        if not args.resume: raise FileExistsError("Existing capacity-control checkpoint; pass --resume")
        state = torch.load(existing[-1], map_location=DEVICE, weights_only=False)
        if json.loads(json.dumps(state["config"])) != settings:
            raise ValueError("Resume checkpoint settings mismatch")
        model.load_state_dict(state["model"]); embedding.load_state_dict(state["embedding"])
        optimizer.load_state_dict(state["optimizer"]); ema.shadow = state["ema"]
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        rng.bit_generator.state = state["numpy_rng"]
        loader.rng.bit_generator.state = state["loader_rng"]
        start_step = int(state["step"])
    model.train(); embedding.train()
    logfile = out / "training.jsonl"
    begun = time.time()
    with logfile.open("a" if start_step else "x", encoding="utf-8") as log:
        for step in range(start_step + 1, (10 if args.smoke else cfg.train.steps) + 1):
            lr = cfg.train.lr * min(1.0, step / max(1, cfg.train.warmup_steps))
            for group in optimizer.param_groups: group["lr"] = lr
            ci_idx = int(rng.integers(len(classes)))
            cls = classes[ci_idx]
            pool = pools[cls]["target"]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for micro in range(2):
                ids = rng.choice(pool, 32, replace=len(pool)<32).tolist()
                x0 = loader._fetch(ids, augment=True)
                noisy = q_sample(model.schedule, x0)
                z = embedding(torch.tensor(ci_idx, device=DEVICE))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.train.amp):
                    pred = model.eps_hat(noisy.x_t, noisy.t, z)
                    loss = F.mse_loss(pred.float(), noisy.eps)
                (loss/2).backward()
                losses.append(float(loss.detach()))
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
            optimizer.step(); ema.update()
            if step == 1 or step % cfg.train.log_every == 0:
                row = dict(step=step, class_name=cls, loss=float(np.mean(losses)), lr=lr,
                           grad_norm=float(grad_norm), effective_diffusion_observations=64,
                           seconds=time.time()-begun)
                log.write(json.dumps(row)+"\n"); log.flush()
                print(f"capacity step {step}/{cfg.train.steps} loss={row['loss']:.5f} {row['seconds']:.0f}s", flush=True)
            if step % cfg.train.ckpt_every == 0 or step == cfg.train.steps or (args.smoke and step == 10):
                save(checkpoints / f"step{step}.pt", step, model, embedding, optimizer, ema, rng, loader, settings)
    if not args.smoke:
        write_json(out / "training_complete.json", dict(steps=cfg.train.steps, elapsed_seconds=time.time()-begun,
                                                        checkpoint=str(checkpoints / f"step{cfg.train.steps}.pt")))


@torch.inference_mode()
def evaluate(args, out, cfg, split):
    path = out / "checkpoints" / f"step{cfg.train.steps}.pt"
    if not path.exists(): raise FileNotFoundError("Capacity control needs final 50k checkpoint")
    settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    model, _, _ = build(cfg, DEVICE)
    embedding = nn.Embedding(len(settings["classes"]), 16).to(DEVICE)
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(state["model"]); embedding.load_state_dict(state["embedding"])
    for m, shadow in zip((model, embedding), state["ema"]):
        for key, value in shadow.items(): m.state_dict()[key].copy_(value)
    model.eval(); embedding.eval()
    loader = DevelopmentLoader(split, "train", DEVICE, 64, 12345)
    pools = class_pools(split, loader, "train")
    instruments = Instruments(split)
    rows = []
    for i, cls in enumerate(settings["classes"]):
        rowpath = out / "evaluation_classes" / f"{cls}.json"
        if rowpath.exists():
            rows.append(json.loads(rowpath.read_text(encoding="utf-8"))); continue
        z = embedding(torch.tensor(i, device=DEVICE))
        real = loader._fetch(pools[cls]["query"])
        ref, clip = instruments.features(real)
        label = split["class_names"].index(cls)
        real_identity = float(((clip @ instruments.text.T).argmax(1) == label).float().mean())
        g = torch.Generator(device=DEVICE).manual_seed(78321)
        samples = []
        for start in range(0, 96, 32):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                samples.append(ddim_sample(model.schedule, make_eps_fn(model, z),
                                           (32,3,64,64), DEVICE, 50, 0, g).cpu())
        metrics = instruments.metrics(torch.cat(samples), ref, label)
        row = dict(class_name=cls, n_generated=96, ddim_steps=50, heldout_real_n=20,
                   heldout_real_ids=pools[cls]["query"], real_semantic_fraction=real_identity,
                   **metrics)
        write_json(rowpath, row); rows.append(row)
        print(f"capacity eval {i+1}/{len(settings['classes'])} {cls} id={metrics['semantic_fraction']:.3f}", flush=True)
    summary = {key: ci([r[key] for r in rows]) for key in
               ("semantic_fraction", "real_semantic_fraction", "sw", "mmd", "clipart_share", "feature_diversity")}
    write_json(out / "evaluation.json", dict(config=settings, rows=rows, summary=summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if args.smoke and args.out.resolve() == DEFAULT_OUT.resolve(): raise ValueError("Smoke output must be separate")
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    cfg = config_from_base(); split = load_officehome_split(str(MANIFEST))
    if args.phase in ("train", "all"): train(args, out, cfg, split)
    if args.phase in ("evaluate", "all") and not args.smoke: evaluate(args, out, cfg, split)


if __name__ == "__main__":
    main()

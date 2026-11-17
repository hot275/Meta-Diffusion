"""Validation-only target-coordinate baseline search for the Office-Home rerun."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from adaptation.budget import AdaptBudget
from adaptation.coordinate import adapt
from episodes.officehome import OfficeHomeLoader, load_officehome_split
from evaluation.metrics_analytic import sliced_wasserstein
from posthoc_controls import load_checkpoint
from tune_office_full_ft import feats, gen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, encoder, transport, cfg, step, ema = load_checkpoint(args.checkpoint, device)
    split = load_officehome_split(str(
        REPO / "experiments/meta_diffusion_officehome_crc/officehome/manifests/officehome_manifest.json"))
    loader = OfficeHomeLoader(split, "val", device, 64, 4321)
    dino = AutoModel.from_pretrained(
        "facebook/dinov2-small", local_files_only=True).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(
        "facebook/dinov2-small", local_files_only=True)
    episodes = []
    for ci, cls in enumerate(split["split"]["val"]):
        for k in (1, 5, 10):
            batch = loader.sample(k, cls)
            episodes.append((cls, k, batch,
                             feats(batch.tgt_query, dino, processor, device).cpu(),
                             4321 + 100 * ci + k))

    candidates = [(0, 0.0)] + [
        (steps, lr)
        for steps in (5, 10, 25, 50, 100)
        for lr in (1e-3, 3e-3, 1e-2, 3e-2)
    ]
    grid = []
    started = time.time()
    for steps, lr in candidates:
        by_k = {1: [], 5: [], 10: []}
        failures = []
        for cls, k, batch, real_features, seed in episodes:
            try:
                budget = AdaptBudget(steps=steps, lr=lr, beta0=cfg.adapt.beta0,
                                     noise_batch=cfg.adapt.noise_batch)
                state = adapt(
                    "target_only", model, encoder, transport, batch, budget,
                    cfg.diffusion.loss_weighting,
                    generator=torch.Generator(device=device).manual_seed(seed + 1))
                fake_features = feats(
                    gen(state.model or model, state.z, seed, device),
                    dino, processor, device).cpu()
                score = float(sliced_wasserstein(
                    fake_features, real_features, 256,
                    generator=torch.Generator().manual_seed(4321)))
                by_k[k].append(score)
                del state
                torch.cuda.empty_cache()
            except Exception as exc:
                failures.append({"class": cls, "K_T": k, "error": repr(exc)})
        row = {
            "steps": steps, "lr": lr, "beta0": cfg.adapt.beta0,
            "failures": failures,
            "per_K": {
                str(k): {
                    "values": by_k[k],
                    "mean": float(np.mean(by_k[k])) if by_k[k] else None,
                }
                for k in by_k
            },
        }
        grid.append(row)
        print("TARGET GRID", steps, lr,
              {k: row["per_K"][str(k)]["mean"] for k in by_k},
              "failures", len(failures), flush=True)
    chosen = {}
    for k in (1, 5, 10):
        valid = [r for r in grid
                 if not r["failures"] and r["per_K"][str(k)]["mean"] is not None]
        best = min(valid, key=lambda r: r["per_K"][str(k)]["mean"])
        chosen[str(k)] = {
            "steps": best["steps"], "lr": best["lr"], "beta0": best["beta0"],
            "mean_validation_dino_sw": best["per_K"][str(k)]["mean"],
        }
    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": step,
        "used_ema": ema,
        "selected_on": "10 validation classes only",
        "metric": "DINOv2 feature SW",
        "grid": grid,
        "chosen": chosen,
        "seconds": time.time() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("CHOSEN", chosen, flush=True)


if __name__ == "__main__":
    main()

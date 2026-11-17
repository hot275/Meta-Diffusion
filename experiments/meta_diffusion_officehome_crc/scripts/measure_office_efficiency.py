"""Measure target-adaptation-only peak memory on frozen Office test supports."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from adaptation.budget import AdaptBudget
from adaptation.coordinate import adapt
from episodes.officehome import OfficeHomeLoader, load_officehome_split
from posthoc_controls import load_checkpoint


def main() -> None:
    root = REPO / "experiments/meta_diffusion_officehome_crc"
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(root / "officehome/checkpoints/officehome_film_linear_seed12345_step50000.pt"))
    parser.add_argument("--budget", default=str(root / "officehome/metrics/full_ft_tuning.json"))
    parser.add_argument("--target-budget")
    parser.add_argument("--out", default=str(root / "officehome/metrics/efficiency_adaptation_only.json"))
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    device = torch.device("cuda")
    model, encoder, transport, cfg, step, _ = load_checkpoint(str(checkpoint), device)
    manifest = load_officehome_split(str(root / "officehome/manifests/officehome_manifest.json"))
    loader = OfficeHomeLoader(manifest, "test", device, 64, 4321)
    budgets = json.loads(Path(args.budget).read_text())["chosen"]
    target_budgets = json.loads(Path(args.target_budget).read_text())["chosen"] if args.target_budget else None
    records = []
    for ci, cls in enumerate(manifest["split"]["test"]):
        for rep in range(8):
            loader.sample(1, cls)
            for wrong in manifest["wrong_source_assignments"][cls]:
                loader.sample(1, wrong)
            for k in (1, 5, 10):
                for arm in ("target_only", "full_ft"):
                    batch = loader.sample(k, cls)
                    if rep != 0:
                        continue
                    choice = budgets[str(k)]
                    target_choice = target_budgets[str(k)] if target_budgets else {
                        "steps": cfg.adapt.steps, "lr": cfg.adapt.lr, "beta0": cfg.adapt.beta0}
                    budget = (
                        AdaptBudget(steps=int(target_choice["steps"]), lr=float(target_choice["lr"]),
                                    beta0=float(target_choice["beta0"]), noise_batch=cfg.adapt.noise_batch)
                        if arm == "target_only" else
                        AdaptBudget(steps=int(choice["steps"]),
                                    lr_weights=float(choice["lr_weights"]), noise_batch=32)
                    )
                    seed = 4321 + 1000 * ci + rep
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    state = adapt(arm, model, encoder, transport, batch, budget,
                                  cfg.diffusion.loss_weighting,
                                  generator=torch.Generator(device=device).manual_seed(seed + 1))
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    peak = torch.cuda.max_memory_allocated()
                    records.append({"class": cls, "K_T": k, "arm": arm, "repeat": 0,
                                    "noise_seed": seed, "target_steps": state.steps_taken,
                                    "adaptation_seconds": seconds,
                                    "adaptation_peak_bytes": int(peak),
                                    "trainable_target_parameters": cfg.model.k if arm == "target_only"
                                    else sum(p.numel() for p in model.parameters())})
                    del state
                    torch.cuda.empty_cache()
        print(f"EFFICIENCY {cls} done", flush=True)
    out = {"checkpoint": str(checkpoint), "checkpoint_step": step,
           "measurement": "repeat-0 frozen test support, adaptation-only peak allocated CUDA bytes; no generation",
           "hardware": "NVIDIA GeForce RTX 5080 16,303 MiB", "rows": records}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()

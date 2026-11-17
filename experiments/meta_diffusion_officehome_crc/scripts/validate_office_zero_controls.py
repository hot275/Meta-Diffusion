"""Prespecified validation-class K=0 arm check before Office-Home test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from episodes.officehome import OfficeHomeLoader, load_officehome_split
from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein
from posthoc_controls import load_checkpoint
from select_office_checkpoint import features, generate


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, encoder, transport, cfg, step, ema = load_checkpoint(args.checkpoint, device)
    split = load_officehome_split(str(
        REPO / "experiments/meta_diffusion_officehome_crc/officehome/manifests/officehome_manifest.json"))
    loader = OfficeHomeLoader(split, "val", device=device, image_size=64, seed=4321)
    dino = AutoModel.from_pretrained(
        "facebook/dinov2-small", local_files_only=True).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(
        "facebook/dinov2-small", local_files_only=True)
    classes = split["split"]["val"]
    rows = []
    for index, cls in enumerate(classes):
        batch = loader.sample(k_shot=1, condition=cls)
        source = encoder(batch.src_support)
        relation_only = transport(torch.zeros_like(source).unsqueeze(0), None).squeeze(0)
        correct = transport(source.unsqueeze(0), None).squeeze(0)
        arms = {
            "correct_transport": [(cls, correct)],
            "relation_only": [(cls, relation_only)],
            "source_reuse": [(cls, source)],
            "wrong_transport": [],
        }
        for offset in (1, 2, 3):
            wrong_cls = classes[(index + offset) % len(classes)]
            wrong_batch = loader.sample(k_shot=1, condition=wrong_cls)
            wrong_z = transport(
                encoder(wrong_batch.src_support).unsqueeze(0), None).squeeze(0)
            arms["wrong_transport"].append((wrong_cls, wrong_z))
        real_features = features(batch.tgt_query, dino, processor, device)
        seed = 4321 + index
        for arm, sources in arms.items():
            for source_cls, z in sources:
                generated_features = features(
                    generate(model, z, seed, device), dino, processor, device)
                sw = sliced_wasserstein(
                    generated_features, real_features, n_proj=256,
                    generator=torch.Generator().manual_seed(4321))
                mmd = energy_mmd(generated_features, real_features)
                rows.append({
                    "class": cls, "arm": arm, "source": source_cls,
                    "noise_seed": seed, "n_generated": 96, "n_real_query": 20,
                    "sw": float(sw), "mmd": float(mmd),
                })
        print("VALIDATION K0", cls, "done", flush=True)
    means = {
        arm: {
            metric: float(np.mean([
                np.mean([r[metric] for r in rows
                         if r["class"] == cls and r["arm"] == arm])
                for cls in classes
            ]))
            for metric in ("sw", "mmd")
        }
        for arm in ("correct_transport", "wrong_transport",
                    "relation_only", "source_reuse")
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": step, "used_ema": ema,
        "status": "validation-only numerical code-path audit; no architecture tuning",
        "wrong_source_rule": "next three classes in frozen validation order",
        "rows": rows, "means": means,
    }, indent=2) + "\n", encoding="utf-8")
    print("VALIDATION K0 CONTROL MEANS", means, flush=True)


if __name__ == "__main__":
    main()

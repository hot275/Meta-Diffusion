"""Locked P3 source-only ResNet-18 separability diagnostic.

The representation and comparison mapping come from protocol_lock.md.  This script never
reads target-population pixels.  It joins source-only centroid distances to the already
generated K_T=0 disease-level correct-versus-different-family semantic effect.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        out[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="artifacts/fitzpatrick_full_clean_m32_v1.json")
    ap.add_argument("--mapping", default="experiments/meta_diffusion_final/configs/p2_wrong_source_maps.json")
    ap.add_argument("--p2-zero", default="experiments/meta_diffusion_final/runs/p2_hierarchical_zero.json")
    ap.add_argument("--root", default=os.environ.get("FITZPATRICK_ROOT", os.path.join(os.environ.get("META_DIFF_DATA_ROOT", "data"), "fitzpatrick17k_verified")))
    ap.add_argument("--out", default="experiments/meta_diffusion_final/metrics/p3_task_separability.json")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=4321)
    a = ap.parse_args()

    with open(a.split, encoding="utf-8") as f:
        split = json.load(f)
    with open(a.mapping, encoding="utf-8") as f:
        maps = json.load(f)
    with open(a.p2_zero, encoding="utf-8") as f:
        result = json.load(f)
    mapping = maps["wrong disease, different family"]
    tasks = sorted(mapping)

    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    transform = weights.transforms()

    needed = sorted(set(tasks) | {mapping[t] for t in tasks})
    centroids: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    with torch.inference_mode():
        for disease in needed:
            hashes = split["conditions"][disease]["src_support"]
            chunks = []
            for start in range(0, len(hashes), a.batch):
                ims = []
                for h in hashes[start:start + a.batch]:
                    path = Path(a.root) / "images" / f"{h}.jpg"
                    with Image.open(path) as im:
                        ims.append(transform(im.convert("RGB")))
                x = torch.stack(ims).to(device)
                feat = torch.nn.functional.normalize(model(x), dim=1)
                chunks.append(feat.cpu())
            all_feat = torch.cat(chunks)
            centroids[disease] = all_feat.mean(0).numpy()
            counts[disease] = len(hashes)

    rows = []
    corr_arm = "wrong disease, different family"
    correct_arm = "correct source + transport"
    for task in tasks:
        wrong = mapping[task]
        distance = float(np.linalg.norm(centroids[task] - centroids[wrong]))
        correct = np.asarray(result["per_cell"][correct_arm]["0"][task]["cls"], dtype=float)
        wrong_values = np.asarray(result["per_cell"][corr_arm]["0"][task]["cls"], dtype=float)
        rows.append({
            "task": task,
            "wrong_source": wrong,
            "source_images_task": counts[task],
            "source_images_wrong": counts[wrong],
            "separation": distance,
            "semantic_effect_correct_minus_wrong": float(np.mean(correct - wrong_values)),
        })

    x = np.asarray([r["separation"] for r in rows])
    y = np.asarray([r["semantic_effect_correct_minus_wrong"] for r in rows])
    rho = spearman(x, y)
    rng = np.random.default_rng(a.seed)
    boot = []
    for _ in range(10000):
        idx = rng.integers(0, len(rows), len(rows))
        value = spearman(x[idx], y[idx])
        if np.isfinite(value):
            boot.append(value)
    ci = ([float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
          if boot else [float("nan"), float("nan")])
    condition_acc = result.get("instrument_ceilings", {}).get("condition", {})
    payload = {
        "encoder": "torchvision ResNet-18 IMAGENET1K_V1",
        "preprocessing": str(transform),
        "population": "Fitzpatrick I-III only",
        "feature": "per-image L2-normalised 512-d penultimate activation; task mean",
        "effect": "K_T=0 family-semantic share, correct minus preassigned different-family wrong",
        "n_independent_tasks": len(rows),
        "spearman_rho": rho,
        "task_bootstrap_95_ci": ci,
        "bootstrap_valid_draws": len(boot),
        "semantic_instrument_accuracy": condition_acc,
        "rows": rows,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

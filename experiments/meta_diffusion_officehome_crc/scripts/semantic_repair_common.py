"""Shared, validation-only Office-Home semantic-repair utilities.

This experiment intentionally does not modify the historical training/evaluation API.
All feature extraction and selection here is limited to train/validation classes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "experiments/meta_diffusion_officehome_crc"
OUT = ROOT / "officehome/semantic_repair_v1"
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
# Hugging Face snapshots its cache environment at import time.
os.environ.setdefault("HF_HOME", str(REPO / ".hf-office-crc"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from episodes.officehome import OfficeHomeLoader, load_officehome_split
from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein
from posthoc_controls import load_checkpoint

MANIFEST = ROOT / "officehome/manifests/officehome_manifest.json"
BASE = ROOT / "officehome/rerun_effective64/checkpoints/officehome_film_linear_seed12345_eff64_step50000.pt"
DEVICE = torch.device("cuda")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(x):
    return F.normalize(x.float(), dim=-1)


def images(x):
    return [Image.fromarray(((v.detach().float().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()) for v in x]


class Instruments:
    def __init__(self, split):
        self.split = split
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(DEVICE).eval().requires_grad_(False)
        self.dp = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(DEVICE).eval().requires_grad_(False)
        self.cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
        names = split["class_names"]
        display = [n.replace("_", " ") for n in names]
        display[names.index("Postit_Notes")] = "Post-it Notes"
        prompts = [f"{p} {c}" for c in display for p in ("a picture of a", "an image of a", "a photo of a")]
        with torch.no_grad():
            tf = self.clip.get_text_features(**self.cp(text=prompts, return_tensors="pt", padding=True).to(DEVICE))
            tf = tf.pooler_output if hasattr(tf, "pooler_output") else tf
            self.text = norm(norm(tf).reshape(65, 3, -1).mean(1))
        cache = np.load(ROOT / "cache/office_dinov2_small.npz")
        labels, domains = cache["labels"], cache["domains"]
        train = np.isin(labels, [names.index(c) for c in split["split"]["train"]])
        self.domain = LogisticRegression(C=10, max_iter=2000, class_weight="balanced", random_state=12345).fit(cache["features"][train], (domains[train] == "Clipart").astype(int))

    @torch.no_grad()
    def features(self, x):
        ims = images(x)
        dino = norm(self.dino(pixel_values=self.dp(images=ims, return_tensors="pt")["pixel_values"].to(DEVICE)).last_hidden_state[:, 0])
        clip = self.clip.get_image_features(**self.cp(images=ims, return_tensors="pt").to(DEVICE))
        clip = norm(clip.pooler_output if hasattr(clip, "pooler_output") else clip)
        return dino, clip

    def metrics(self, x, ref, label):
        df, cf = self.features(x)
        prob = (cf @ self.text.T).argmax(1)
        return {
            "sw": float(sliced_wasserstein(df.cpu(), ref.cpu(), 256, generator=torch.Generator().manual_seed(4321))),
            "mmd": float(energy_mmd(df.cpu(), ref.cpu())),
            "semantic_fraction": float((prob == label).float().mean()),
            "clipart_share": float(self.domain.predict(df.cpu().numpy()).mean()),
            "feature_diversity": float(torch.pdist(df).mean()),
        }


def aggregate(rows, keys=("split", "route", "steps")):
    result = []
    groups = sorted({tuple(r[k] for k in keys) for r in rows})
    for group in groups:
        rr = [r for r in rows if tuple(r[k] for k in keys) == group]
        cs = sorted({r["class"] for r in rr})
        item = dict(zip(keys, group))
        item.update(n_classes=len(cs), n_rows=len(rr))
        for metric in ("sw", "mmd", "semantic_fraction", "clipart_share", "feature_diversity"):
            item[metric] = float(np.mean([np.mean([r[metric] for r in rr if r["class"] == c]) for c in cs]))
        result.append(item)
    return result


def grid(path, rows, titles, cell=112):
    canvas = Image.new("RGB", (140 + cell * len(titles), 38 + (cell + 24) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(titles):
        draw.text((140 + j * cell, 8), title, fill="black")
    for i, (name, xs) in enumerate(rows):
        y = 38 + i * (cell + 24)
        draw.text((4, y + 35), name, fill="black")
        for j, im in enumerate(images(torch.stack(xs))):
            canvas.paste(im.resize((cell, cell)), (140 + j * cell, y))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def canonical_supports(loader, batch):
    """Keep support preprocessing identical across CNN and cached-feature arms."""
    from dataclasses import replace
    return replace(batch,
                   src_support=loader._fetch(batch.provenance["source_support_ids"]),
                   tgt_support=loader._fetch(batch.provenance["target_support_ids"]))


class DevelopmentLoader(OfficeHomeLoader):
    """Reuse exact decoded pixels; retain train/val Product/Clipart records only."""

    def _load_images(self):
        path = OUT / "cache/train_val_pixels72.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert saved["manifest_sha256"] == sha256(MANIFEST)
            assert saved["image_size"] == self.image_size == 64
            self.records = saved["records"]
            return saved["pixels"].to(self.device)
        pixels = super()._load_images()
        allowed = set(self.split["split"]["train"] + self.split["split"]["val"])
        idx = [i for i, (_, domain, label) in enumerate(self.records)
               if domain in ("Product", "Clipart") and self.split["class_names"][label] in allowed]
        self.records = [self.records[i] for i in idx]
        pixels = pixels[idx]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(pixels=pixels.cpu(), records=self.records, image_size=self.image_size,
                        manifest_sha256=sha256(MANIFEST)), path)
        return pixels


def load_data(which, seed=20260923):
    if which not in ("train", "val"):
        raise ValueError("Semantic-repair development must not access outer-test tasks")
    split = load_officehome_split(str(MANIFEST))
    return split, DevelopmentLoader(split, which, DEVICE, 64, seed)


def frozen_features(loader, instruments):
    """DINO features of canonical 64px images, keyed by immutable manifest IDs."""
    path = OUT / "cache/train_val_dino64.pt"
    if path.exists():
        data = torch.load(path, map_location="cpu", weights_only=True)
        assert data["manifest_sha256"] == sha256(MANIFEST)
        return data
    allowed = set(loader.split["split"]["train"] + loader.split["split"]["val"])
    records = [(rid, dom, lab) for rid, dom, lab in loader.records
               if dom in ("Product", "Clipart") and loader.split["class_names"][lab] in allowed]
    feats, cfeats = [], []
    with torch.no_grad():
        for start in range(0, len(records), 96):
            batch = records[start:start + 96]
            df, cf = instruments.features(loader._fetch([r[0] for r in batch]))
            feats.append(df.cpu()); cfeats.append(cf.cpu())
            if start % 960 == 0:
                print(f"feature cache {start}/{len(records)}", flush=True)
    data = dict(ids=[r[0] for r in records], domains=[r[1] for r in records], labels=[r[2] for r in records],
                dino=torch.cat(feats), clip=torch.cat(cfeats), manifest_sha256=sha256(MANIFEST),
                preprocessing="OfficeHomeLoader canonical center crop 64px; frozen processors",
                classes=sorted(allowed))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data

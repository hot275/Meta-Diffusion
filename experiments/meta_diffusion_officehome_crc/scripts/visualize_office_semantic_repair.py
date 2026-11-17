"""Fixed-sample comparison, no best-image picking and no GPU use."""
import json
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "officehome/semantic_repair_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pil(x):
    return Image.fromarray(((x.float().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy())


def main():
    arms = ("cnn_continue", "dino", "dino_semantic", "dino_semantic_cfg")
    metrics = {arm: read(OUT / "pilot" / arm / "validation/metrics.json") for arm in arms}
    manifest = read(ROOT / "officehome/manifests/officehome_manifest.json")
    classes = manifest["split"]["val"][:6]
    pixels = torch.load(OUT / "cache/train_val_pixels72.pt", map_location="cpu", weights_only=True)
    index = {row[0]: i for i, row in enumerate(pixels["records"])}
    def real(rid):
        return pixels["pixels"][index[rid], 4:68, 4:68].permute(2, 0, 1).float() / 127.5 - 1
    # Fixed maximum predeclared scale, not an image- or metric-selected display.
    scales = dict(cnn_continue=1, dino=1, dino_semantic=1, dino_semantic_cfg=3)
    titles = ["Product", "Clipart", "CNN +2k", "DINO +2k", "DINO + semantic", "+ CFG scale 3"]
    cell, left, top = 140, 110, 54
    canvas = Image.new("RGB", (left+cell*6, top+(cell+20)*len(classes)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), "Validation: first six classes, repeat 0, sample 0, paired noise; no sample selection", fill="black")
    for j, title in enumerate(titles):
        draw.text((left+j*cell+3, 30), title, fill="black")
    for ci, cls in enumerate(classes):
        selected = {}
        for arm in arms:
            selected[arm] = next(r for r in metrics[arm]["rows"] if r["class"] == cls and r["repeat"] == 0
                                and r["route"] == "correct_transport" and r["guidance"] == scales[arm])
        p = selected["cnn_continue"]["provenance"]
        xs = [real(p["source_support_ids"][0]), real(p["target_query_ids"][0])]
        for arm in arms:
            xs.append(torch.load(OUT / "pilot" / arm / "validation" / selected[arm]["sample_path"], map_location="cpu", weights_only=True)[0])
        y = top + ci*(cell+20)
        draw.text((4, y+55), cls, fill="black")
        for j, x in enumerate(xs):
            canvas.paste(pil(x).resize((cell, cell)), (left+j*cell, y))
    dest = OUT / "figures/pilot_comparison.png"
    dest.parent.mkdir(exist_ok=True)
    canvas.save(dest)
    print(dest)


if __name__ == "__main__":
    main()

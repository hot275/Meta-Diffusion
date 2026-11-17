"""Download the two frozen evaluators into the cache that the experiment scripts read.

No model of the paper uses pretrained weights. DINOv2-small and CLIP ViT-B/32 are used only to score generated
images, and the scripts load them offline from <repository>/.hf-office-crc (they set HF_HOME to that folder and
HF_HUB_OFFLINE to 1). Run this once after cloning, with network access:

    python tools/fetch_evaluators.py
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(REPO / ".hf-office-crc")
os.environ["HF_HUB_OFFLINE"] = "0"

from huggingface_hub import snapshot_download  # noqa: E402

for name in ("facebook/dinov2-small", "openai/clip-vit-base-patch32"):
    path = snapshot_download(name)
    print(name, "->", path)

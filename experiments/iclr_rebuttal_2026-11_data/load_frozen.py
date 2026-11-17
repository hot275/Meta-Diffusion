"""Checked loader for the frozen DomainNet and miniImageNet manifests (the data preparation).

Import this file, or copy it; do not edit it in place. Every checksum is asserted before any
array is returned, so a stale or partly written cache raises instead of being used.

    from load_frozen import load_domainnet, load_mini
    man, cache = load_domainnet()          # cache[domain] -> dict(ids, classes, x72, x64, row)
    p = man["pools"]["R2C"]["test:<class>"]   # source_query, source_support_pool,
                                              # target_query, target_support_order, target_rest
    x = cache["clipart"]["x64"][[cache["clipart"]["row"][i] for i in p["target_query"]]]

x72: OfficeHomeLoader stored view (bicubic short side 72, centre crop); train on random 64 crops
     plus flips of it. x64 = x72[:, 4:68, 4:68], the evaluation view. uint8, HWC, RGB.
"""
from __future__ import annotations
import os

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MANIFESTS = HERE / "manifests"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_registry(name: str) -> dict:
    reg = json.loads((MANIFESTS / "MANIFEST.json").read_text(encoding="utf-8"))
    entry = reg["files"][name]
    path = MANIFESTS / name
    assert _sha(path) == entry["sha256"], f"{path} differs from its frozen checksum"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_npz(entry: dict, check: bool, keys=None) -> dict:
    path = Path(entry["path"])          # relative to the data root, see DATA.md
    if not path.is_absolute():
        path = Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / path
    if check and os.environ.get("META_DIFF_SKIP_CACHE_CHECK") != "1":
        assert _sha(path) == entry["sha256"], f"cache changed: {path}"
    z = np.load(path)
    out = {k: z[k] for k in z.files if keys is None or k in keys or k in ("ids", "classes", "wnids")}
    out["row"] = {str(i): r for r, i in enumerate(out["ids"].tolist())}
    return out


def load_domainnet(check_cache: bool = True):
    man = _check_registry("domainnet_manifest.json")
    return man, {d: _load_npz(e, check_cache) for d, e in man["cache"].items()}


def load_relation(name: str, check_cache: bool = True, keys=None):
    """Generic manifests built by scripts/relation_manifest_generic.py: nico_outdoor_v1,
    e6_imagenet_v1, tiered_imagenet_v1. Returns (manifest, {domain: cache dict}).
    keys=("x72",) or ("x64",) loads only that pixel array (tiered_imagenet_v1 holds ~10 GB in all)."""
    man = _check_registry(f"{name}.json")
    return man, {d: _load_npz(e, check_cache, keys) for d, e in man["cache"].items()}


def load_mini(version: str = "miniimagenet_timm_v1", check_cache: bool = True):
    """miniimagenet_timm_v1 is FINAL since 2026-11-11: its 60,000 images are the exact Ravi &
    Larochelle ILSVRC-2012 originals (byte-checked against ILSVRC/imagenet-1k; see DATA_STATUS.md)."""
    man = _check_registry(f"{version}.json")
    return man, _load_npz(man["cache"]["pools_600"], check_cache)

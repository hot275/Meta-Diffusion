"""Create a nested meta-training-task subset while preserving validation/test diseases.

This is for the optional representation-strength experiment only. It never moves a disease
between partitions: omitted training diseases become unused, and validation/test streams are
copied byte-for-byte from the parent split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parent")
    ap.add_argument("--fraction", type=float, required=True, choices=(0.25, 0.5))
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    parent_path = a.parent if os.path.isabs(a.parent) else os.path.join(_ROOT, a.parent)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(_ROOT, a.out)
    if os.path.exists(out_path):
        raise SystemExit(f"refusing to overwrite existing split: {out_path}")
    with open(parent_path, encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("dataset") != "fitzpatrick17k":
        raise SystemExit(f"not a Fitzpatrick17k split: {parent_path}")

    full_train = sorted(payload["split"]["train"])
    order = list(full_train)
    random.Random(a.seed).shuffle(order)
    n_keep = max(1, int(math.floor(len(full_train) * a.fraction)))
    keep_train = sorted(order[:n_keep])
    keep = set(keep_train + payload["split"]["val"] + payload["split"]["test"])

    out = dict(payload)
    out["builder"] = "subset_fitz_tasks.py"
    out["config"] = dict(payload["config"])
    out["config"].update({
        "parent_checksum": payload["checksum"],
        "meta_train_fraction": a.fraction,
        "meta_train_subset_seed": a.seed,
        "full_train_task_count": len(full_train),
    })
    out["split"] = {
        "train": keep_train,
        "val": list(payload["split"]["val"]),
        "test": list(payload["split"]["test"]),
    }
    out["conditions"] = {
        name: streams for name, streams in payload["conditions"].items() if name in keep
    }
    ids = sorted(
        image_hash
        for streams in out["conditions"].values()
        for stream in ("src_support", "src_query", "tgt_support_reserve", "tgt_query")
        for image_hash in streams[stream]
    )
    if len(ids) != len(set(ids)):
        raise SystemExit("parent split contains an image in more than one stream")
    out["n_images"] = len(ids)
    out["checksum"] = hashlib.sha256("".join(ids).encode()).hexdigest()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"parent training diseases: {len(full_train)}")
    print(f"selected {100*a.fraction:.0f}%: {len(keep_train)} ({', '.join(keep_train)})")
    print(f"validation/test preserved: {len(out['split']['val'])}/{len(out['split']['test'])}")
    print(f"checksum: {out['checksum']}")
    print(f"written: {os.path.relpath(out_path, _ROOT)}")


if __name__ == "__main__":
    main()

"""List every ILSVRC-2012 train/validation row of ILSVRC/imagenet-1k at the pinned revision by
reading only the image.path and label columns (no image bytes), remotely or from local files.

Writes <out_csv>: split, shard, row, hf_path, filename (original ILSVRC name), wnid, label.
The token is read by huggingface_hub from its default location and never printed.

Usage: python -I imagenet_listing.py <files_json> <out_csv> [--local <dir>]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

REV = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
PAT = re.compile(r"^(n\d{8})_(\d+)(?:_(n\d{8}))?\.JPEG$")       # train: wnid_id_wnid.JPEG
VAL = re.compile(r"^(ILSVRC2012_val_\d{8})(?:_(n\d{8}))?\.JPEG$")


def read_one(spec, local):
    path = spec["path"]
    if local:
        t = pq.read_table(Path(local) / path, columns=["image.path", "label"])
    else:
        from huggingface_hub import HfFileSystem
        with HfFileSystem().open(f"datasets/ILSVRC/imagenet-1k@{REV}/{path}", "rb",
                                 block_size=1 << 16, cache_type="readahead") as f:
            t = pq.ParquetFile(f).read(columns=["image.path", "label"])
    return path, [r["path"] for r in t.column("image").to_pylist()], t.column("label").to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files_json"); ap.add_argument("out_csv"); ap.add_argument("--local", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    files = json.loads(Path(a.files_json).read_text(encoding="utf-8"))["files"]
    t0, n = time.time(), 0
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as ex:
        w = csv.writer(fh)
        w.writerow(["split", "shard", "row", "hf_path", "filename", "wnid", "label"])
        for k, (shard, paths, labels) in enumerate(ex.map(lambda s: read_one(s, a.local), files)):
            split = "train" if "/train-" in shard else "validation"
            for i, (p, lab) in enumerate(zip(paths, labels)):
                if split == "train":
                    m = PAT.match(p)
                    assert m and (m.group(3) in (None, m.group(1))), p
                    fn, wn = f"{m.group(1)}_{m.group(2)}.JPEG", m.group(1)
                else:
                    m = VAL.match(p)
                    assert m, p
                    fn, wn = f"{m.group(1)}.JPEG", m.group(2) or ""
                w.writerow([split, Path(shard).name, i, p, fn, wn, lab])
                n += 1
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{len(files)} shards, {n} rows, {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {n} rows in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

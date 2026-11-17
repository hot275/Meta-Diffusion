"""Byte-level comparison of the exact Ravi & Larochelle images (read from the local ILSVRC-2012
train parquet shards) with the provisional timm copy. Read-only; run with `python -I`.

Every train shard is first checked against its LFS SHA-256 from imagenet1k_files.json.

Usage: python -I ravi_bytes.py <files_json> <imagenet_dir> <ravi_names_csv> <out_csv> <out_json>
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def work(task):
    import pyarrow.parquet as pq
    path, want_sha, want_size, rows = task
    p = Path(path)
    assert p.stat().st_size == want_size and sha_file(p) == want_sha, f"shard differs from LFS hash: {p.name}"
    t = pq.read_table(p, columns=["image"])
    col = t.column("image")
    out = []
    for row, fname in rows:
        img = col[row].as_py()
        hp = img["path"]
        stem = hp[:hp.rfind("_")] + ".JPEG" if hp.count("_") == 2 else hp
        out.append((p.name, row, fname, stem, hashlib.sha256(img["bytes"]).hexdigest()))
    return out


def main():
    files_json, idir, names_csv, out_csv, out_json = map(Path, sys.argv[1:6])
    spec = {Path(f["path"]).name: f for f in json.loads(files_json.read_text(encoding="utf-8"))["files"]}
    names = list(csv.DictReader(names_csv.open(encoding="utf-8")))
    by_shard = defaultdict(list)
    for r in names:
        by_shard[r["imagenet_hf_shard"]].append((int(r["imagenet_hf_row"]), r["ilsvrc_filename"]))
    tasks = [(str(idir / "data" / s), spec[s]["sha256"], spec[s]["size"], rows) for s, rows in sorted(by_shard.items())]
    got = {}
    with Pool(4) as pool:
        for k, res in enumerate(pool.imap_unordered(work, tasks)):
            for shard, row, fname, stem, sha in res:
                assert stem == fname, f"row {shard}:{row} holds {stem}, expected {fname}"
                got[fname] = sha
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(tasks)} shards", flush=True)
    rows, same = [], 0
    for r in names:
        eq = got[r["ilsvrc_filename"]] == r["timm_sha256"]
        same += eq
        rows.append({**r, "imagenet_sha256": got[r["ilsvrc_filename"]], "bytes_identical": eq})
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    res = {"images": len(rows), "bytes_identical": same, "different": len(rows) - same,
           "shards_read_and_hash_verified": len(tasks),
           "different_examples": [r["ilsvrc_filename"] for r in rows if not r["bytes_identical"]][:20]}
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

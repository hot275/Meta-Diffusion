"""Byte-level check of the Hugging Face DomainNet copy against the official BU archives.

Official side: the parts of the official zips already on disk (the contiguous prefix
<domain>.zip and any <domain>.zip.partK range files). Local headers are parsed (these zips use
no data descriptors), each complete member is inflated, and its CRC-32 is checked against the
header before its SHA-256 is recorded. Range files start mid-member, so they are scanned for the
header signature; a candidate counts only if the name matches the list layout and the CRC holds.

Mirror side: every parquet row's image bytes are hashed and keyed by the last three components of
image_path (<domain>/<class>/<file>).

Raises if any overlapping image differs, or if the mirror's path set for the four domains is not
exactly the cleaned lists. Read-only; run with `python -I`.

Usage: python -I verify_mirror.py <bu_download_dir> <mirror_dir> <out_json>
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

DOMAINS = ("clipart", "painting", "real", "sketch")
NAME_RE = re.compile(r"^(clipart|painting|real|sketch)/[a-z0-9_]+/[a-z]+_\d{3}_\d{6}\.(jpg|png)$")
SIG = b"PK\x03\x04"


def scan_segment(buf: bytes, out: dict, stats: Counter) -> None:
    pos = 0
    while True:
        pos = buf.find(SIG, pos)
        if pos < 0 or pos + 30 > len(buf):
            return
        flags, method = struct.unpack("<HH", buf[pos + 6:pos + 10])
        crc, csize, usize, nlen, xlen = struct.unpack("<IIIHH", buf[pos + 14:pos + 30])
        name_b = buf[pos + 30:pos + 30 + nlen]
        try:
            name = name_b.decode("utf-8")
        except UnicodeDecodeError:
            pos += 4; continue
        start = pos + 30 + nlen + xlen
        if not NAME_RE.match(name) or flags & 0x8 or method not in (0, 8):
            pos += 4; continue
        if start + csize > len(buf):
            stats["incomplete_at_end"] += 1
            return
        data = buf[start:start + csize]
        try:
            raw = zlib.decompressobj(-15).decompress(data) if method == 8 else data
        except zlib.error:
            pos += 4; continue
        if len(raw) != usize or (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
            stats["crc_or_size_mismatch_candidates"] += 1
            pos += 4; continue
        out[name] = hashlib.sha256(raw).hexdigest()
        stats["official_members"] += 1
        pos = start + csize


def official_hashes(bu: Path) -> tuple[dict, Counter]:
    out, stats = {}, Counter()
    for d in DOMAINS:
        for f in sorted((bu / d).glob(f"{d}.zip*")):
            scan_segment(f.read_bytes(), out, stats)
    return out, stats


def main() -> None:
    import pyarrow.parquet as pq
    bu, mirror, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    off, stats = official_hashes(bu)
    print(f"official complete members: {len(off)} {dict(stats)}", flush=True)
    lists = {}
    for d in DOMAINS:
        for s in ("train", "test"):
            for line in (bu / "txt" / f"{d}_{s}.txt").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p, lab = line.rsplit(" ", 1)
                    lists[p] = (int(lab), s)
    compared, mismatched, mirror_paths = Counter(), [], defaultdict(int)
    mirror_split_mismatch = 0
    for sh in sorted((mirror / "data").glob("*.parquet")):
        pf = pq.ParquetFile(sh)
        split = sh.name.split("-")[0]
        for batch in pf.iter_batches(batch_size=2048, columns=["image", "image_path"]):
            for img, path in zip(batch.column("image").to_pylist(), batch.column("image_path").to_pylist()):
                key = "/".join(Path(path.replace("\\", "/")).parts[-3:])
                mirror_paths[key] += 1
                if key in lists and lists[key][1] != split:
                    mirror_split_mismatch += 1
                if key in off:
                    dom = key.split("/")[0]
                    compared[dom] += 1
                    if hashlib.sha256(img["bytes"]).hexdigest() != off[key]:
                        mismatched.append(key)
        print(f"{sh.name} done; compared so far {dict(compared)}", flush=True)
    ours = {p for p in mirror_paths if p.split("/")[0] in DOMAINS}
    res = {
        "official_complete_members_hashed": len(off), "official_scan_stats": dict(stats),
        "compared_per_domain": dict(compared), "mismatched": len(mismatched),
        "mismatch_examples": mismatched[:20],
        "mirror_rows_total": sum(mirror_paths.values()),
        "mirror_paths_duplicated": sum(1 for v in mirror_paths.values() if v > 1),
        "mirror_four_domain_paths": len(ours), "cleaned_list_paths": len(lists),
        "lists_missing_from_mirror": len(set(lists) - ours),
        "mirror_extra_paths": len(ours - set(lists)),
        "official_split_disagreements": mirror_split_mismatch,
    }
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    assert not mismatched, "mirror bytes differ from the official archive"
    assert res["lists_missing_from_mirror"] == 0 and res["mirror_extra_paths"] == 0
    assert res["mirror_paths_duplicated"] == 0
    assert min(compared.get(d, 0) for d in DOMAINS) >= 1000, "too few overlapping images in a domain"
    print("MIRROR VERIFIED")


if __name__ == "__main__":
    main()

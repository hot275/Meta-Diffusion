"""Record URL, size and SHA-256 of downloaded archives in archives.json (one entry per path).

Usage: python -I record_archive.py <archives.json> <path> <url> [<expected_bytes>] [<expected_sha256>]
Raises if the size or hash differs from an expected value that is given.
"""
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

out, path, url = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
exp_bytes = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
exp_sha = sys.argv[5].lower() if len(sys.argv) > 5 else None

h = hashlib.sha256()
with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
size, digest = path.stat().st_size, h.hexdigest()
if exp_bytes is not None and size != exp_bytes:
    raise AssertionError(f"{path}: {size} bytes, server said {exp_bytes}")
if exp_sha is not None and digest != exp_sha:
    raise AssertionError(f"{path}: sha256 {digest} != expected {exp_sha}")
db = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
db[str(path)] = {"url": url, "bytes": size, "sha256": digest,
                 "expected_bytes": exp_bytes, "expected_sha256": exp_sha,
                 "recorded": dt.datetime.now().isoformat(timespec="seconds")}
tmp = out.with_suffix(".tmp")
tmp.write_text(json.dumps(db, indent=1, sort_keys=True), encoding="utf-8")
tmp.replace(out)
print(f"{size} {digest} {path}")

"""Write manifests/MANIFEST.json: SHA-256 and size of every file in manifests/ (except itself).

A file already registered must keep its checksum: a frozen manifest that changed raises.
Usage: python -I write_registry.py <manifests_dir>
"""
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
reg_path = d / "MANIFEST.json"
reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"files": {}}
MUTABLE = {"archives.json"}            # the download log grows as archives land
for p in sorted(d.iterdir()):
    if p.name == "MANIFEST.json" or not p.is_file() or p.suffix == ".tmp":
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    old = reg["files"].get(p.name)
    if old and old["sha256"] != h and p.name not in MUTABLE:
        raise AssertionError(f"frozen file changed: {p.name}")
    if not old or old["sha256"] != h:
        reg["files"][p.name] = {"sha256": h, "bytes": p.stat().st_size,
                                "registered": dt.datetime.now().isoformat(timespec="seconds")}
reg_path.write_text(json.dumps(reg, indent=1, sort_keys=True), encoding="utf-8")
for k, v in reg["files"].items():
    print(v["sha256"], v["bytes"], k)

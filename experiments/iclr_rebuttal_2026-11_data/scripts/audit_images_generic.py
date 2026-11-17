"""Generic image audit: decode, SHA-256, 256-bit dHash and the OfficeHomeLoader 72x72 view for a
list of images held in zip, tar or parquet containers. Read-only on the containers; run with
`python -I`.

Input CSV columns: id, domain, class, container_type (zip|tar|parquet), container_path, member
  (zip/tar member name, or the row index for parquet, whose image column is a {bytes, path} struct)
Writes, per domain: <audit_dir>/images_<domain>.csv and <cache_dir>/full72_<domain>.npy, whose row
  order (row72) is the sorted order of the domain's ids; plus <audit_dir>/audit_summary.json.

Usage: python -I audit_images_generic.py <items_csv> <audit_dir> <cache_dir> [--workers 10]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
import time
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from domainnet_audit import STORE, dhash256, office_resize_crop  # noqa: E402

_OPEN = {}


def _container(kind, path):
    key = (kind, path)
    if key not in _OPEN:
        if kind == "zip":
            _OPEN[key] = zipfile.ZipFile(path)
        elif kind == "tar":
            t = tarfile.open(path)
            _OPEN[key] = (t, {m.name: m for m in t.getmembers() if m.isfile()})
        else:
            raise ValueError(kind)
    return _OPEN[key]


def _decode(raw):
    import hashlib
    import warnings
    from PIL import Image
    rec = {"sha256": hashlib.sha256(raw).hexdigest(), "nbytes": len(raw), "width": -1, "height": -1,
           "mode": "", "decode_ok": False, "error": "", "warnings": "", "dhash256": ""}
    arr = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            im = Image.open(io.BytesIO(raw))
            rec["mode"], (rec["width"], rec["height"]) = im.mode, im.size
            im.load()
            rgb = im.convert("RGB")
        rec["warnings"] = " | ".join(sorted({str(w.message)[:80] for w in caught}))[:200]
        rec["dhash256"] = dhash256(rgb)
        arr = office_resize_crop(rgb)
        rec["decode_ok"] = True
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    return rec, arr


def _task(task):
    kind, path, items = task
    out = []
    if kind == "parquet":
        import pyarrow.parquet as pq
        col = pq.read_table(path, columns=["image"]).column("image")
        for iid, member in items:
            img = col[int(member)].as_py()
            out.append((iid, img.get("path") or "", *_decode(img["bytes"])))
    elif kind == "zip":
        z = _container(kind, path)
        for iid, member in items:
            out.append((iid, member, *_decode(z.read(member))))
    else:
        t, idx = _container(kind, path)
        for iid, member in items:
            out.append((iid, member, *_decode(t.extractfile(idx[member]).read())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items"); ap.add_argument("audit_dir"); ap.add_argument("cache_dir")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    adir, cdir = Path(a.audit_dir), Path(a.cache_dir)
    adir.mkdir(parents=True, exist_ok=True); cdir.mkdir(parents=True, exist_ok=True)
    items = list(csv.DictReader(open(a.items, encoding="utf-8")))
    assert len({r["id"] for r in items}) == len(items), "duplicate ids"
    meta = {r["id"]: r for r in items}
    doms = sorted({r["domain"] for r in items})
    row72, mm, filled = {}, {}, {}
    for d in doms:
        ids = sorted(r["id"] for r in items if r["domain"] == d)
        row72.update({i: k for k, i in enumerate(ids)})
        f = cdir / f"full72_{d}.npy"
        if f.exists():
            raise FileExistsError(f)
        mm[d] = np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(len(ids), STORE, STORE, 3))
        filled[d] = np.zeros(len(ids), dtype=bool)
    groups = defaultdict(list)
    for r in items:
        groups[(r["container_type"], r["container_path"])].append((r["id"], r["member"]))
    tasks = []
    for (kind, path), its in sorted(groups.items()):
        step = len(its) if kind == "parquet" else 512
        tasks += [(kind, path, its[i:i + step]) for i in range(0, len(its), step)]
    t0, rows, n = time.time(), defaultdict(list), 0
    with Pool(a.workers) as pool:
        for res in pool.imap_unordered(_task, tasks):
            for iid, ref, rec, arr in res:
                r = meta[iid]; d = r["domain"]; k = row72[iid]
                assert not filled[d][k]
                if arr is not None:
                    mm[d][k] = arr
                filled[d][k] = True
                rows[d].append({"id": iid, "domain": d, "class": r["class"], "row72": k,
                                "source_ref": f"{Path(r['container_path']).name}:{r['member']}",
                                "embedded_path": ref, **rec})
                n += 1
            if n and n % 20000 < 600:
                print(f"{n}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for d in doms:
        mm[d].flush()
        assert filled[d].all(), f"{d}: rows never written"
        rs = sorted(rows[d], key=lambda x: x["id"])
        with (adir / f"images_{d}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
        fails = [x for x in rs if not x["decode_ok"]]
        summary[d] = {"images": len(rs), "classes": len({x["class"] for x in rs}),
                      "decode_failures": len(fails), "failure_examples": [(x["id"], x["error"]) for x in fails[:20]],
                      "cmyk_or_non_rgb_modes": dict(__import__("collections").Counter(x["mode"] for x in rs if x["mode"] not in ("RGB", "L")))}
    summary["seconds"] = round(time.time() - t0, 1)
    (adir / "audit_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

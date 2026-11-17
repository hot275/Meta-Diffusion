"""DomainNet audit: every archive member decoded, hashed and, if it is in the cleaned lists,
resized into a 72x72 uint8 array with exactly the OfficeHomeLoader resize and crop.

Run with `python -I`. The zip is untrusted data: it is only read, and member names are checked.

Usage:
  python -I domainnet_audit.py <download_dir> <out_dir> <cache_dir> <domain> [--workers 10]

Writes:
  <out_dir>/images_<domain>.csv     one row per archive member (cleaned-list rows flagged)
  <out_dir>/audit_<domain>.json     counts, decode failures, list/archive consistency
  <cache_dir>/full72_<domain>.npy   uint8 [N_listed, 72, 72, 3] in the CSV's row72 order
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import warnings
import zipfile
from multiprocessing import Pool
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

PUBLISHED_CLEANED = {"clipart": 48129, "painting": 72266, "real": 172947, "sketch": 69128}
STORE = 72          # OfficeHomeLoader stores image_size + 8 = 72 for 64x64 models
_ZIP = None


def office_resize_crop(im: Image.Image, size: int = STORE) -> np.ndarray:
    """Copied from episodes/officehome.py OfficeHomeLoader._load_images (not imported: that
    method reads the Office-Home parquet shards)."""
    w, h = im.size; scale = size / min(w, h)
    im = im.resize((round(w*scale), round(h*scale)), Image.Resampling.BICUBIC)
    left = (im.width-size)//2; top = (im.height-size)//2
    return np.asarray(im.crop((left, top, left+size, top+size)), dtype=np.uint8)


def dhash256(im: Image.Image) -> str:
    g = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return np.packbits(bits).tobytes().hex()


def _init(zpath: str) -> None:
    global _ZIP
    _ZIP = zipfile.ZipFile(zpath)
    warnings.simplefilter("error", Image.DecompressionBombWarning)


def _work(task):
    name, want72 = task
    raw = _ZIP.read(name)
    rec = {"sha256": hashlib.sha256(raw).hexdigest(), "zip_bytes": len(raw), "width": -1,
           "height": -1, "mode": "", "decode_ok": False, "error": "", "warnings": "", "dhash256": ""}
    arr = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")         # recorded per image; a truncated file raises
            im = Image.open(io.BytesIO(raw))
            rec["mode"], (rec["width"], rec["height"]) = im.mode, im.size
            im.load()
            rgb = im.convert("RGB")
        rec["warnings"] = " | ".join(sorted({str(w.message)[:80] for w in caught}))[:200]
        rec["dhash256"] = dhash256(rgb)
        if want72:
            arr = office_resize_crop(rgb)
            assert arr.shape == (STORE, STORE, 3), arr.shape
        rec["decode_ok"] = True
    except Exception as e:                          # recorded and counted, never silent
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    return name, rec, arr


def safe_member(name: str, domain: str) -> bool:
    p = PurePosixPath(name)
    return (not p.is_absolute() and ".." not in p.parts and ":" not in name and "\\" not in name
            and len(p.parts) >= 1 and p.parts[0] == domain)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("download_dir"); ap.add_argument("out_dir"); ap.add_argument("cache_dir")
    ap.add_argument("domain", choices=sorted(PUBLISHED_CLEANED))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    dl, out, cache, dom = Path(a.download_dir), Path(a.out_dir), Path(a.cache_dir), a.domain
    out.mkdir(parents=True, exist_ok=True); cache.mkdir(parents=True, exist_ok=True)
    zpath = dl / dom / f"{dom}.zip"
    t0 = time.time()

    listed = {}
    for split in ("train", "test"):
        for line in (dl / "txt" / f"{dom}_{split}.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            path, lab = line.rsplit(" ", 1)
            assert path not in listed, f"{path} listed twice"
            listed[path] = (int(lab), split)
    assert len(listed) == PUBLISHED_CLEANED[dom], (dom, len(listed))

    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        assert bad is None, f"CRC failure in {zpath}: {bad}"
        infos = [i for i in z.infolist() if not i.is_dir()]
    names = [i.filename for i in infos]
    unsafe = [n for n in names if not safe_member(n, dom)]
    assert not unsafe, f"unsafe member names: {unsafe[:5]}"
    assert len(set(names)) == len(names), "duplicate member names"
    missing = sorted(set(listed) - set(names))
    assert not missing, f"{len(missing)} listed images absent from archive, e.g. {missing[:3]}"

    # class name -> label must be a bijection consistent with the folder name
    lab_of = {}
    for path, (lab, _) in listed.items():
        cls = PurePosixPath(path).parts[1]
        assert lab_of.setdefault(cls, lab) == lab, f"class {cls} has two labels"
    assert len(set(lab_of.values())) == len(lab_of) == 345, len(lab_of)

    order = sorted(names)
    row72 = {n: i for i, n in enumerate(sorted(listed))}
    mm = np.lib.format.open_memmap(cache / f"full72_{dom}.npy", mode="w+", dtype=np.uint8,
                                   shape=(len(row72), STORE, STORE, 3))
    filled = np.zeros(len(row72), dtype=bool)
    rows = []
    with Pool(a.workers, initializer=_init, initargs=(str(zpath),)) as pool:
        for k, (name, rec, arr) in enumerate(pool.imap_unordered(
                _work, [(n, n in listed) for n in order], chunksize=64)):
            parts = PurePosixPath(name).parts
            lab, split = listed.get(name, (lab_of.get(parts[1], -1), ""))
            r = {"id": name, "domain": dom, "class": parts[1] if len(parts) > 2 else "",
                 "label": lab, "official_split": split, "listed": name in listed,
                 "row72": row72.get(name, -1), **rec}
            if arr is not None:
                mm[r["row72"]] = arr; filled[r["row72"]] = True
            rows.append(r)
            if (k + 1) % 20000 == 0:
                print(f"{dom}: {k + 1}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    mm.flush(); del mm
    rows.sort(key=lambda r: r["id"])
    fails_listed = [r for r in rows if r["listed"] and not r["decode_ok"]]
    assert filled.sum() == len(row72) - len(fails_listed), "cache rows not all written"

    with (out / f"images_{dom}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = {
        "domain": dom, "archive": str(zpath), "archive_members": len(names),
        "listed_cleaned": len(listed), "published_cleaned": PUBLISHED_CLEANED[dom],
        "unlisted_members": len(names) - len(listed),
        "official_split_counts": {s: sum(1 for v in listed.values() if v[1] == s) for s in ("train", "test")},
        "decode_failures_listed": len(fails_listed),
        "decode_failures_unlisted": sum(1 for r in rows if not r["listed"] and not r["decode_ok"]),
        "decode_failure_examples": [(r["id"], r["error"]) for r in fails_listed[:20]],
        "classes": len(lab_of), "store_size": STORE,
        "cache": str(cache / f"full72_{dom}.npy"),
        "per_class_listed_ok": {c: sum(1 for r in rows if r["listed"] and r["decode_ok"] and r["class"] == c)
                                for c in sorted(lab_of)},
        "seconds": round(time.time() - t0, 1),
    }
    (out / f"audit_{dom}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_class_listed_ok"}, indent=1))


if __name__ == "__main__":
    main()

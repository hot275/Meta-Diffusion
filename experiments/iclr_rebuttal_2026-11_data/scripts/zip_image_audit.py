"""Generic image-archive audit (zip or tar): safe member names, CRC/readability, decode every
image, count images per class folder. Read-only; run with `python -I`.

Usage: python -I zip_image_audit.py <archive> <out_json> <class_depth> [--workers 10]
  class_depth: index of the path component that names the class (0-based).
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
import warnings
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import PurePosixPath

from PIL import Image

IMG = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
_A = None


def _init(path):
    global _A
    _A = zipfile.ZipFile(path) if zipfile.is_zipfile(path) else tarfile.open(path)


def _read(name):
    if isinstance(_A, zipfile.ZipFile):
        return _A.read(name)
    return _A.extractfile(name).read()


def _work(name):
    try:
        raw = _read(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            im = Image.open(io.BytesIO(raw)); im.load(); im.convert("RGB")
        return name, True, ""
    except Exception as e:
        return name, False, f"{type(e).__name__}: {e}"[:200]


def safe(n: str) -> bool:
    p = PurePosixPath(n)
    return not p.is_absolute() and ".." not in p.parts and ":" not in n and "\\" not in n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive"); ap.add_argument("out"); ap.add_argument("class_depth", type=int)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    if zipfile.is_zipfile(a.archive):
        with zipfile.ZipFile(a.archive) as z:
            members = [i.filename for i in z.infolist() if not i.is_dir()]
            links = 0
    else:
        with tarfile.open(a.archive) as t:
            infos = t.getmembers()
            links = sum(1 for i in infos if i.issym() or i.islnk() or i.isdev())
            members = [i.name for i in infos if i.isfile()]
    unsafe = [m for m in members if not safe(m)]
    assert not unsafe and links == 0, (unsafe[:5], links)
    imgs = [m for m in members if PurePosixPath(m).suffix.lower() in IMG]
    other = sorted(set(members) - set(imgs))
    fails = []
    with Pool(a.workers, initializer=_init, initargs=(a.archive,)) as pool:
        for k, (n, ok, err) in enumerate(pool.imap_unordered(_work, imgs, chunksize=64)):
            if not ok:
                fails.append((n, err))
            if (k + 1) % 20000 == 0:
                print(f"{k + 1}/{len(imgs)} {time.time() - t0:.0f}s", flush=True)
    per_class = Counter(PurePosixPath(m).parts[a.class_depth] for m in imgs)
    out = {"archive": a.archive, "members": len(members), "images": len(imgs),
           "non_image_members": other[:50], "n_non_image": len(other),
           "decode_failures": len(fails), "failure_examples": fails[:20],
           "classes": len(per_class), "min_per_class": min(per_class.values()),
           "max_per_class": max(per_class.values()), "per_class": dict(sorted(per_class.items())),
           "seconds": round(time.time() - t0, 1)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_class", "non_image_members")}, indent=1))


if __name__ == "__main__":
    main()

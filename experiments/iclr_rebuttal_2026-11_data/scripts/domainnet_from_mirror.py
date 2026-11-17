"""DomainNet audit + extraction from the verified Hugging Face copy (used only after
verify_mirror.py has passed and the protocol has approved the copy).

Produces exactly what domainnet_audit.py + extract_listed.py produce from the official zips:
  <audit_dir>/images_<domain>.csv, <audit_dir>/audit_<domain>.json,
  <cache_dir>/full72_<domain>.npy (row72 = index of the id in the sorted cleaned list),
  <extract_root>/<domain>/<class>/<file> holding the image bytes unchanged.
The id of an image is its path in the official cleaned lists. Read-only on the mirror; run with
`python -I`.

Usage: python -I domainnet_from_mirror.py <bu_download_dir> <mirror_dir> <audit_dir> <cache_dir> <extract_root>
"""
from __future__ import annotations

import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from domainnet_audit import PUBLISHED_CLEANED, STORE, _work  # noqa: E402
import domainnet_audit  # noqa: E402

DOMAINS = ("clipart", "painting", "real", "sketch")


def _work_bytes(task):
    """Same decode/hash/resize as domainnet_audit._work, on bytes instead of a zip member."""
    name, raw = task

    class _Z:                                   # domainnet_audit._work reads _ZIP.read(name)
        @staticmethod
        def read(_):
            return raw
    domainnet_audit._ZIP = _Z
    return _work((name, True))


def main() -> None:
    import pyarrow.parquet as pq
    bu, mirror, adir, cache, xroot = map(Path, sys.argv[1:6])
    for d in (adir, cache):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    listed = {}
    for d in DOMAINS:
        for s in ("train", "test"):
            for line in (bu / "txt" / f"{d}_{s}.txt").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p, lab = line.rsplit(" ", 1)
                    listed[p] = (int(lab), s)
    rowidx, mm, filled, rows = {}, {}, {}, {d: [] for d in DOMAINS}
    for d in DOMAINS:
        ids = sorted(p for p in listed if p.startswith(d + "/"))
        assert len(ids) == PUBLISHED_CLEANED[d]
        rowidx.update({p: i for i, p in enumerate(ids)})
        mm[d] = np.lib.format.open_memmap(cache / f"full72_{d}.npy", mode="w+", dtype=np.uint8,
                                          shape=(len(ids), STORE, STORE, 3))
        filled[d] = np.zeros(len(ids), dtype=bool)
        dest = xroot / d
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f"{dest} is not empty")
        dest.mkdir(parents=True, exist_ok=True)
    xres = xroot.resolve()
    with Pool(10) as pool:
        for sh in sorted((mirror / "data").glob("*.parquet")):
            for batch in pq.ParquetFile(sh).iter_batches(batch_size=1024, columns=["image", "image_path"]):
                tasks = []
                for img, path in zip(batch.column("image").to_pylist(), batch.column("image_path").to_pylist()):
                    key = "/".join(PurePosixPath(path.replace("\\", "/")).parts[-3:])
                    if key.split("/")[0] in DOMAINS:
                        assert key in listed, f"mirror path not in the cleaned lists: {key}"
                        tasks.append((key, img["bytes"]))
                for (key, raw), (name, rec, arr) in zip(tasks, pool.map(_work_bytes, tasks, chunksize=32)):
                    d, cls, fn = PurePosixPath(key).parts
                    i = rowidx[key]
                    assert not filled[d][i], f"{key} appears twice in the mirror"
                    if arr is not None:
                        mm[d][i] = arr
                    filled[d][i] = True
                    target = (xroot / d / cls / fn).resolve()
                    assert xres in target.parents
                    target.parent.mkdir(exist_ok=True)
                    target.write_bytes(raw)
                    lab, split = listed[key]
                    rows[d].append({"id": key, "domain": d, "class": cls, "label": lab,
                                    "official_split": split, "listed": True, "row72": i, **rec})
            print(f"{sh.name} done {time.time() - t0:.0f}s", flush=True)
    for d in DOMAINS:
        mm[d].flush()
        assert filled[d].all(), f"{d}: {int((~filled[d]).sum())} listed images absent from the mirror"
        rs = sorted(rows[d], key=lambda r: r["id"])
        with (adir / f"images_{d}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
        fails = [r for r in rs if not r["decode_ok"]]
        on_disk = sum(1 for p in (xroot / d).rglob("*") if p.is_file())
        assert on_disk == len(rs) == PUBLISHED_CLEANED[d], (d, on_disk, len(rs))
        classes = sorted({r["class"] for r in rs})
        assert len(classes) == 345
        summary = {"domain": d, "source": "hf mirror wltjr1007/DomainNet@ee20570 (byte-verified)",
                   "listed_cleaned": len(rs), "published_cleaned": PUBLISHED_CLEANED[d],
                   "official_split_counts": {s: sum(1 for r in rs if r["official_split"] == s) for s in ("train", "test")},
                   "decode_failures_listed": len(fails),
                   "decode_failure_examples": [(r["id"], r["error"]) for r in fails[:20]],
                   "images_with_pil_warnings": sum(1 for r in rs if r["warnings"]),
                   "classes": len(classes), "extracted_files": on_disk, "store_size": STORE,
                   "per_class_listed_ok": {c: sum(1 for r in rs if r["decode_ok"] and r["class"] == c) for c in classes},
                   "seconds": round(time.time() - t0, 1)}
        (adir / f"audit_{d}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "per_class_listed_ok"}))


if __name__ == "__main__":
    main()

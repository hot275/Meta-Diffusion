"""miniImageNet: audit the timm/mini-imagenet parquet shards, then freeze the Ravi & Larochelle
64/16/20 class split, per-class pools and the 72/64 uint8 cache.

Run with `python -I`. The parquet shards are untrusted data and are only read.

Source deviation (approved, 2026-11-11): the images come from the
Hugging Face copy timm/mini-imagenet. Its 100 class IDs equal the Ravi & Larochelle classes,
but its image lists are not verified to be the 600 images named in the Ravi CSVs. Its "train"
(500/class) and "validation" (100/class) splits both come from ImageNet-1k train: together they
are the 600 images per class used here. Its "test" split (50/class, ImageNet-1k val) is not read
at all (protocol, 2026-11-11: use only the 600 ImageNet-train images per class).

Rules (fixed before any model sees the data), mirroring the CIFAR domain-shift protocol
(episodes/domainshift.py: 600 images -> source 350 = support 300 + query 50, target 250):
  D1/D2 duplicates     : groups by bytes SHA-256 and by identical 256-bit dHash over the 600-image
                         sets of all 100 classes. A group spanning more than one class is removed
                         whole; inside one class only the first id is kept.
  Pools (all classes)  : rng = default_rng([20261121, class_index]) permutes the usable ids;
                         source_support_pool = first 300, source_query = next 50,
                         target_support_order = next 20 (K_T <= 20), target_query = next 100,
                         target_rest = the rest (~130; never a scoring reference: for the
                         abundant-support G1 coordinate and the class evaluator, as the
                         the benchmark experiments asked). The CIFAR protocol's 250-image target side
                         is thus split 20 / 100 / rest instead of 20 / 230.
                         Pools are clean images; the benchmark session applies the corruptions.

Usage: python -I mini_build.py <parquet_dir> <ravi_csv_dir> <audit_dir> <cache_dir> <manifest_dir>
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

STORE = 72
N_SP, N_SQ, N_TS, N_TQ, MIN_REST = 300, 50, 20, 100, 50
SEED_POOL = 20261121
EXPECTED = {"train": (50000, 500), "validation": (10000, 100)}   # the "test" split is never read


def office_resize_crop(im: Image.Image, size: int = STORE) -> np.ndarray:
    """Copied from episodes/officehome.py OfficeHomeLoader._load_images."""
    w, h = im.size; scale = size / min(w, h)
    im = im.resize((round(w*scale), round(h*scale)), Image.Resampling.BICUBIC)
    left = (im.width-size)//2; top = (im.height-size)//2
    return np.asarray(im.crop((left, top, left+size, top+size)), dtype=np.uint8)


def dhash256(im: Image.Image) -> str:
    g = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel()).tobytes().hex()


def _work(raw: bytes):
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


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    import pyarrow.parquet as pq
    pdir, cdir, adir, cache, mdir = map(Path, sys.argv[1:6])
    out = mdir / "miniimagenet_manifest.json"
    if out.exists():
        raise FileExistsError(f"already frozen: {out}")
    for d in (adir, cache, mdir):
        d.mkdir(parents=True, exist_ok=True)

    ravi = {}
    for s in ("train", "val", "test"):
        with (cdir / f"{s}.csv").open(encoding="utf-8") as f:
            ravi[s] = sorted({r["label"] for r in csv.DictReader(f)})
    assert [len(ravi[s]) for s in ("train", "val", "test")] == [64, 16, 20]
    wnids_all = sorted(sum(ravi.values(), []))
    assert len(set(wnids_all)) == 100

    shards = sorted([*(pdir / "data").glob("train-*.parquet"), *(pdir / "data").glob("validation-*.parquet")])
    assert len(shards) == 16, len(shards)
    meta = json.loads(pq.read_schema(shards[0]).metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    assert sorted(names) == wnids_all, "mirror classes differ from the Ravi classes"

    rows, x72_parts = [], []
    with Pool(10) as pool:
        for sh in shards:
            split = sh.name.split("-")[0]
            t = pq.read_table(sh, columns=["image", "label"]).to_pylist()
            res = pool.map(_work, [r["image"]["bytes"] for r in t], chunksize=64)
            for i, (r, (rec, arr)) in enumerate(zip(t, res)):
                rows.append({"id": f"{sh.name}:{i}", "hf_split": split, "wnid": names[r["label"]],
                             "label": r["label"], "path": r["image"].get("path") or "",
                             "row72": len(rows), **rec})
                x72_parts.append(arr if arr is not None else np.zeros((STORE, STORE, 3), np.uint8))
            print(f"{sh.name}: {len(t)} rows", flush=True)
    x72 = np.stack(x72_parts); del x72_parts

    for split, (n, per) in EXPECTED.items():
        rs = [r for r in rows if r["hf_split"] == split]
        assert len(rs) == n, (split, len(rs))
        c = defaultdict(int)
        for r in rs:
            c[r["wnid"]] += 1
        assert set(c.values()) == {per} and len(c) == 100, (split, set(c.values()))
    fails = [r for r in rows if not r["decode_ok"]]
    with (adir / "miniimagenet_images.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    pool600 = [r for r in rows if r["hf_split"] in ("train", "validation") and r["decode_ok"]]
    removed, dup = set(), {}
    for key in ("sha256", "dhash256"):
        groups = defaultdict(list)
        for r in pool600:
            groups[r[key]].append(r)
        cross = within = 0
        for g in groups.values():
            if len(g) < 2:
                continue
            if len({r["wnid"] for r in g}) > 1:
                cross += 1; removed.update(r["id"] for r in g)
            else:
                within += 1; removed.update(r["id"] for r in sorted(g, key=lambda r: r["id"])[1:])
        dup[key] = {"groups_crossing_classes_removed_whole": cross, "groups_within_class_kept_first": within}
    dup["images_removed"] = len(removed)
    usable = defaultdict(list)
    for r in pool600:
        if r["id"] not in removed:
            usable[r["wnid"]].append(r["id"])

    pools = {}
    for ci, wn in enumerate(wnids_all):
        ids = sorted(usable[wn])
        p = np.random.default_rng([SEED_POOL, ci]).permutation(ids).tolist()
        e = {"source_support_pool": p[:N_SP], "source_query": p[N_SP:N_SP + N_SQ],
             "target_support_order": p[N_SP + N_SQ:N_SP + N_SQ + N_TS],
             "target_query": p[N_SP + N_SQ + N_TS:N_SP + N_SQ + N_TS + N_TQ],
             "target_rest": p[N_SP + N_SQ + N_TS + N_TQ:]}
        assert len(e["target_query"]) == N_TQ and len(e["target_rest"]) >= MIN_REST, (wn, len(ids))
        flat = [x for v in e.values() for x in v]
        assert len(flat) == len(set(flat)) == len(ids)
        split = next(s for s in ("train", "val", "test") if wn in ravi[s])
        pools[f"{split}:{wn}"] = e

    by_id = {r["id"]: r for r in rows}
    keep = sorted((x for wn in wnids_all for x in usable[wn]), key=lambda i: by_id[i]["row72"])
    idx = np.array([by_id[i]["row72"] for i in keep])
    xk = x72[idx]
    assert (xk.reshape(len(keep), -1).max(1) > 0).all()
    f600 = cache / "miniimagenet_600_x72_x64.npz"
    np.savez(f600, ids=np.array(keep), wnids=np.array([by_id[i]["wnid"] for i in keep]),
             x72=xk, x64=np.ascontiguousarray(xk[:, 4:68, 4:68]))

    role = {i: name for key, e in pools.items() for name, ids in e.items() for i in ids}
    splitof = {wn: s for s, wns in ravi.items() for wn in wns}
    sel = mdir / "miniimagenet_selected_images.csv"
    with sel.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "wnid", "class_split", "pool_role", "npz", "npz_row", "hf_split", "path", "sha256"])
        for row, i in enumerate(keep):
            r = by_id[i]
            w.writerow([i, r["wnid"], splitof[r["wnid"]], role[i], f600.name, row, r["hf_split"],
                        r["path"], r["sha256"]])

    man = {
        "selected_images_table": {"path": str(sel), "sha256": sha_file(sel)},
        "dataset": "miniImageNet classes (Ravi & Larochelle 64/16/20), images from timm/mini-imagenet",
        "deviation": ("Image lists not verified identical to the Ravi CSVs; same 100 class IDs. "
                      "600 ImageNet-train images per class = timm train (500) + validation (100)."),
        "rules": __doc__, "seed_pools": SEED_POOL,
        "pool_sizes": {"source_support_pool": N_SP, "source_query": N_SQ,
                       "target_support_order": N_TS, "target_query": N_TQ,
                       "target_rest": "the remaining usable images of the class"},
        "split": ravi, "class_names": names,
        "decode_failures": len(fails), "decode_failure_examples": [(r["id"], r["error"]) for r in fails[:20]],
        "duplicates": dup, "usable_counts": {wn: len(usable[wn]) for wn in wnids_all},
        "cache": {"pools_600": {"path": str(f600), "sha256": sha_file(f600), "images": len(keep)}},
        "excluded": "timm 'test' split (50/class, ImageNet-1k val): not read, not cached, not used",
        "cache_note": ("x72 = OfficeHomeLoader stored view (bicubic short side to 72, centre crop); "
                       "x64 = x72[:, 4:68, 4:68]. ids are '<shard>:<row>' of the parquet shards."),
        "parquet_sha256": {sh.name: sha_file(sh) for sh in shards},
        "audit_sha256": sha_file(adir / "miniimagenet_images.csv"),
        "pools": pools,
    }
    out.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("decode_failures", "duplicates")}, indent=1))
    print("min usable per class:", min(man["usable_counts"].values()))


if __name__ == "__main__":
    main()

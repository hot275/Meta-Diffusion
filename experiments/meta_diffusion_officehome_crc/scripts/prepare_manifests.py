"""Freeze Office-Home and PathMNIST manifests before evaluator/model outcomes."""
from __future__ import annotations
import os

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("META_DIFF_DATA_ROOT", "data"))
OFFICE = DATA / "officehome_mirror"
CRC = DATA / "pathmnist" / "pathmnist_64.npz"
LABELS = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def image_hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def prepare_office() -> None:
    files = sorted(OFFICE.glob("*.parquet"))
    if len(files) != 3:
        raise RuntimeError(f"expected 3 Office parquet files, found {len(files)}")
    meta = json.loads(pq.ParquetFile(files[0]).schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    rows, counts, corrupt = [], Counter(), []
    for shard in files:
        table = pq.read_table(shard, columns=["image", "domain", "label"])
        for row_in_shard, record in enumerate(table.to_pylist()):
            domain, label = record["domain"], int(record["label"])
            raw = record["image"]["bytes"]
            item_id = f"{shard.name}:{row_in_shard}"
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    width, height = im.size
            except Exception as exc:
                corrupt.append({"id": item_id, "error": repr(exc)})
                continue
            cls = names[label]
            rows.append({
                "id": item_id, "shard": shard.name, "row": row_in_shard,
                "domain": domain, "class": cls, "label": label,
                "width": width, "height": height,
                "sha256": hashlib.sha256(raw).hexdigest(), "readable": True,
            })
            counts[(domain, cls)] += 1

    domains = sorted({r["domain"] for r in rows})
    wanted = {d.lower(): d for d in domains}
    product, clipart = wanted["product"], wanted.get("clipart", wanted.get("clip_art"))
    if clipart is None:
        raise RuntimeError(f"cannot identify Clipart domain from {domains}")
    eligible = sorted(c for c in names if counts[(product, c)] >= 32 and counts[(clipart, c)] >= 30)
    excluded = sorted(set(names) - set(eligible))
    if len(eligible) == 65:
        shuffled = list(eligible)
        np.random.default_rng(12345).shuffle(shuffled)
        split = {"train": shuffled[:45], "val": shuffled[45:55], "test": shuffled[55:65]}
        rule = "65 eligible: alphabetical then NumPy default_rng(12345).shuffle; 45/10/10"
    else:
        n = len(eligible)
        n_val = max(8, int(round(0.15 * n)))
        n_test = max(8, int(round(0.15 * n)))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise RuntimeError("insufficient eligible classes for >=8 validation and >=8 test")
        shuffled = list(eligible)
        np.random.default_rng(12345).shuffle(shuffled)
        split = {"train": shuffled[:n_train], "val": shuffled[n_train:n_train+n_val], "test": shuffled[n_train+n_val:]}
        rule = f"{n} eligible: deterministic round(15%) with minima 8; {n_train}/{n_val}/{n_test}"

    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["domain"], r["class"])].append(r)
    pools = {}
    for split_name in ("val", "test"):
        for cls in split[split_name]:
            rng = np.random.default_rng(4321)
            p = sorted(by_key[(product, cls)], key=lambda x: x["id"])
            c = sorted(by_key[(clipart, cls)], key=lambda x: x["id"])
            p_order = rng.permutation(len(p)).tolist()
            c_order = rng.permutation(len(c)).tolist()
            p_query = [p[i]["id"] for i in p_order[:16]]
            p_support = [p[i]["id"] for i in p_order[16:]]
            c_query = [c[i]["id"] for i in c_order[:20]]
            c_support = [c[i]["id"] for i in c_order[20:]]
            pools[f"{split_name}:{cls}"] = {
                "product_query": p_query, "product_support_pool": p_support,
                "clipart_query": c_query, "clipart_support_order": c_support,
                "nested_K": {"1": c_support[:1], "5": c_support[:5], "10": c_support[:10]},
            }
            assert set(p_query).isdisjoint(p_support)
            assert set(c_query).isdisjoint(c_support)
            assert c_support[:1] == c_support[:5][:1] == c_support[:10][:1]

    test_order = split["test"]
    wrong = {c: [test_order[(i+j) % len(test_order)] for j in (1, 2, 3)]
             for i, c in enumerate(test_order)}
    manifest = {
        "source": "flwrlabs/office-home mirror of canonical Office-Home",
        "package_files": [{"path": str(f), "bytes": f.stat().st_size, "sha256": digest(f)} for f in files],
        "domains": domains, "class_names": names, "corrupt": corrupt,
        "counts": {f"{d}|{c}": counts[(d, c)] for d in domains for c in names},
        "eligible": eligible, "excluded": excluded, "eligibility_rule": "Product>=32 and Clipart>=30",
        "split_rule": rule, "split_seed": 12345, "split": split,
        "pool_seed": 4321, "pools": pools, "wrong_source_assignments": wrong,
    }
    manifest["canonical_sha256"] = canonical_hash(manifest)
    write_json(ROOT / "officehome/manifests/officehome_manifest.json", manifest)
    csv_path = ROOT / "officehome/manifests/officehome_images.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def prepare_crc() -> None:
    expected_md5 = "55aa9c1e0525abe5a6b9d8343a507616"
    actual_md5 = digest(CRC, "md5")
    if actual_md5 != expected_md5:
        raise RuntimeError(f"PathMNIST MD5 mismatch: {actual_md5} != {expected_md5}")
    with np.load(CRC) as z:
        shapes = {k: list(z[k].shape) for k in z.files}
        counts = {}
        labels_by_split = {}
        for split_name in ("train", "val", "test"):
            y = z[f"{split_name}_labels"].reshape(-1).astype(int)
            labels_by_split[split_name] = y
            counts[split_name] = {LABELS[i]: int((y == i).sum()) for i in range(9)}

        given_order = ["MUC", "NORM", "STR", "LYM", "TUM", "ADI", "DEB", "BACK", "MUS"]
        computed = np.random.default_rng(12345).permutation(LABELS).tolist()
        if computed != given_order:
            raise RuntimeError(f"CRC permutation mismatch: {computed} != {given_order}")
        folds = [
            {"fold": 1, "test": ["MUC", "NORM", "STR"], "val": ["LYM"], "train": ["TUM", "ADI", "DEB", "BACK", "MUS"]},
            {"fold": 2, "test": ["LYM", "TUM", "ADI"], "val": ["DEB"], "train": ["BACK", "MUS", "MUC", "NORM", "STR"]},
            {"fold": 3, "test": ["DEB", "BACK", "MUS"], "val": ["MUC"], "train": ["NORM", "STR", "LYM", "TUM", "ADI"]},
        ]
        assert Counter(x for fold in folds for x in fold["test"]) == Counter(LABELS)

        source_labels = np.concatenate([labels_by_split["train"], labels_by_split["val"]])
        rng_eval = np.random.default_rng(8765)
        evaluator = {}
        for i, name in enumerate(LABELS):
            idx = np.flatnonzero(source_labels == i)
            order = rng_eval.permutation(idx).tolist()
            evaluator[name] = {"train": order[:500], "source_val": order[500:700]}

        test_y = labels_by_split["test"]
        pools = {}
        for fold in folds:
            for name in fold["test"]:
                i = LABELS.index(name)
                target_idx = np.flatnonzero(test_y == i)
                source_idx = np.flatnonzero(source_labels == i)
                reserved = set(evaluator[name]["train"] + evaluator[name]["source_val"])
                source_idx = np.array([x for x in source_idx if int(x) not in reserved])
                rng = np.random.default_rng(4321)
                tq = rng.permutation(target_idx).tolist()
                so = rng.permutation(source_idx).tolist()
                if len(tq) < 116 or len(so) < 32:
                    raise RuntimeError(f"insufficient CRC pool for {name}: target={len(tq)}, source={len(so)}")
                pools[name] = {
                    "owning_fold": fold["fold"], "source_support_order": so,
                    "target_query": tq[:96], "target_support_order": tq[96:],
                    "nested_K": {"1": tq[96:97], "5": tq[96:101], "20": tq[96:116]},
                }
                assert set(tq[:96]).isdisjoint(tq[96:])

        sample_hashes = {}
        test_images = z["test_images"]
        for name, pool in pools.items():
            sample_hashes[name] = {
                "target_query": [image_hash(test_images[i]) for i in pool["target_query"]],
                "target_support_20": [image_hash(test_images[i]) for i in pool["nested_K"]["20"]],
            }

    manifest = {
        "source": "MedMNIST official Zenodo record 10519652",
        "medmnist_metadata_version": "3.0.2 (official info.py inspected 2026-09-22)",
        "path": str(CRC), "bytes": CRC.stat().st_size, "expected_md5": expected_md5,
        "md5": actual_md5, "sha256": digest(CRC), "array_shapes": shapes,
        "labels": LABELS, "counts": counts, "source_definition": "train+val (100K)",
        "target_definition": "test (7,180)", "fold_seed": 12345,
        "computed_permutation": computed, "folds": folds, "evaluator_seed": 8765,
        "evaluator_exclusions": evaluator, "pool_seed": 4321, "pools": pools,
        "selected_image_hashes": sample_hashes,
    }
    manifest["canonical_sha256"] = canonical_hash(manifest)
    write_json(ROOT / "crc/manifests/pathmnist_manifest.json", manifest)


if __name__ == "__main__":
    prepare_office()
    prepare_crc()
    print("PASS: manifests frozen")

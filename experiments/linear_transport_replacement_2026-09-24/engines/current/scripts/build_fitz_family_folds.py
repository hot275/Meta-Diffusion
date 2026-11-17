"""Build the pre-registered pathology-family cross-validation folds.

The fold membership is read from the locked JSON configuration. Eligibility and stream
allocation use only annotations, verified-clean membership and duplicate metadata; no model
output is read. Existing output files are never overwritten unless ``--force`` is supplied.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import random
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from runner.build_fitz_splits import components, near_duplicate_groups  # noqa: E402


def load_clean_family_pools(root: str, field: str,
                            source_phototypes=(1, 2, 3),
                            target_phototypes=(4, 5, 6)) -> tuple[dict, dict]:
    clean: set[str] = set()
    with open(os.path.join(root, "manifest.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("status") in ("ok", "cached") or
                    (row.get("verified") == "True" and
                     row.get("clean_eligible") == "True")):
                clean.add(row["md5hash"])

    placed: dict[str, tuple[str, str]] = {}
    missing_family = 0
    with open(os.path.join(root, "fitzpatrick17k.csv"), encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if field not in (reader.fieldnames or []):
            raise SystemExit(f"annotation field {field!r} is absent; fields={reader.fieldnames}")
        for row in reader:
            try:
                phototype = int(row["fitzpatrick_scale"])
            except (TypeError, ValueError):
                phototype = -1
            domain = ("source" if phototype in source_phototypes else
                      "target" if phototype in target_phototypes else None)
            family = row[field].strip()
            if row["md5hash"] not in clean or domain is None:
                continue
            if not family:
                missing_family += 1
                continue
            placed[row["md5hash"]] = (family, domain)

    before = len(placed)
    root_of = components(near_duplicate_groups(root))
    duplicate_members: dict[str, list[str]] = collections.defaultdict(list)
    for h in placed:
        if h in root_of:
            duplicate_members[root_of[h]].append(h)

    dropped = across_families = across_domains = 0
    for hashes in duplicate_members.values():
        if len(hashes) < 2:
            continue
        if len({placed[h][0] for h in hashes}) > 1:
            across_families += 1
        if len({placed[h][1] for h in hashes}) > 1:
            across_domains += 1
        keep = min(hashes)
        for h in hashes:
            if h != keep:
                placed.pop(h)
                dropped += 1

    pools: dict[str, dict[str, list[str]]] = collections.defaultdict(
        lambda: {"source": [], "target": []})
    for h, (family, domain) in placed.items():
        pools[family][domain].append(h)
    for family in pools:
        pools[family]["source"].sort()
        pools[family]["target"].sort()

    stats = {
        "verified_clean_with_phototype_and_family_before_dedup": before,
        "missing_family": missing_family,
        "known_duplicate_images_dropped": dropped,
        "duplicate_components_across_families": across_families,
        "duplicate_components_across_domains": across_domains,
        "images_after_dedup": len(placed),
    }
    return dict(pools), stats


def build_fold(root: str, protocol: dict, fold: dict, pools: dict, stats: dict) -> dict:
    seed = 20260917
    min_source = int(protocol["eligibility"]["min_source"])
    reserve = int(protocol["eligibility"]["target_support_reserve"])
    min_query = int(protocol["eligibility"]["min_target_query"])
    m_source = int(protocol["training"]["m_source"])
    source_query = int(protocol["training"]["source_query"])

    eligible = sorted(f for f, p in pools.items()
                      if len(p["source"]) >= min_source and
                      len(p["target"]) >= reserve + min_query)
    declared = sorted(set(fold["train"] + fold["val"] + fold["test"]))
    if declared != eligible:
        raise SystemExit(
            f"fold {fold['fold']} declarations do not equal count-based eligible families\n"
            f"declared={declared}\neligible={eligible}")

    conditions: dict[str, dict] = {}
    for role in ("train", "val", "test"):
        for family in fold[role]:
            src = list(pools[family]["source"])
            tgt = list(pools[family]["target"])
            rng = random.Random(seed + 1000 * int(fold["fold"]) +
                                sum(ord(ch) for ch in family))
            rng.shuffle(src)
            rng.shuffle(tgt)
            if role == "train":
                src_query = src[:source_query]
                src_support = src[source_query:]
                if len(src_support) < m_source:
                    raise AssertionError(f"{family} cannot fund the training source streams")
            else:
                src_query = []
                src_support = src
            conditions[family] = {
                "split": role,
                "src_support": src_support,
                "src_query": src_query,
                "tgt_support_reserve": tgt[:reserve],
                "tgt_query": tgt[reserve:],
            }

    ids = [h for c in conditions.values()
           for key in ("src_support", "src_query", "tgt_support_reserve", "tgt_query")
           for h in c[key]]
    if len(ids) != len(set(ids)):
        raise AssertionError("an image appears in more than one stream within a fold")

    counts = {family: {
        "source": len(pools[family]["source"]),
        "target": len(pools[family]["target"]),
        "target_query": len(conditions[family]["tgt_query"]),
    } for family in declared}
    allocation_record = {
        family: {"split": c["split"],
                 "src_support": c["src_support"],
                 "src_query": c["src_query"],
                 "tgt_support_reserve": c["tgt_support_reserve"],
                 "tgt_query": c["tgt_query"]}
        for family, c in sorted(conditions.items())
    }
    return {
        "builder": "scripts/build_fitz_family_folds.py",
        "dataset": "fitzpatrick17k",
        "task_field": protocol["task_field"],
        "fold": int(fold["fold"]),
        "relation": {
            "name": "phenotype",
            "source": protocol.get("source_population", "Fitzpatrick I-III"),
            "target": protocol.get("target_population", "Fitzpatrick IV-VI"),
        },
        "config": {
            "seed": seed,
            "m_source": m_source,
            "src_query": source_query,
            "tgt_support_reserve": reserve,
            "tgt_query_min": min_query,
            "source_phototypes": protocol.get("source_phototypes", [1, 2, 3]),
            "target_phototypes": protocol.get("target_phototypes", [4, 5, 6]),
            "cross_validation": protocol.get(
                "cross_validation", "paired consecutive outer-test families"),
        },
        "split": {key: list(fold[key]) for key in ("train", "val", "test")},
        "conditions": conditions,
        "family_counts_after_dedup": counts,
        "dedup": stats,
        "n_images": len(ids),
        "checksum": hashlib.sha256("".join(sorted(ids)).encode()).hexdigest(),
        "allocation_checksum": hashlib.sha256(
            json.dumps(allocation_record, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.environ.get(
        "FITZPATRICK_ROOT", os.path.join(os.environ.get("META_DIFF_DATA_ROOT", "data"), "fitzpatrick17k_verified")))
    ap.add_argument("--config", default=os.path.join(
        _ROOT, "experiments", "meta_diffusion_final", "configs", "p1_family.json"))
    ap.add_argument("--out-dir", default=os.path.join(
        _ROOT, "experiments", "meta_diffusion_final", "manifests"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        protocol = json.load(f)
    pools, stats = load_clean_family_pools(
        args.root, protocol["task_field"],
        tuple(protocol.get("source_phototypes", [1, 2, 3])),
        tuple(protocol.get("target_phototypes", [4, 5, 6])))
    os.makedirs(args.out_dir, exist_ok=True)

    print("post-dedup family counts")
    for family in sorted(pools):
        print(f"  {family:<30} source={len(pools[family]['source']):>5} "
              f"target={len(pools[family]['target']):>5}")
    print("dedup", json.dumps(stats, sort_keys=True))

    for fold in protocol["folds"]:
        payload = build_fold(args.root, protocol, fold, pools, stats)
        prefix = protocol.get("output_prefix", "p1_family")
        path = os.path.join(args.out_dir, f"{prefix}_fold{fold['fold']}.json")
        if os.path.exists(path) and not args.force:
            raise SystemExit(f"refusing to overwrite {path}; pass --force after inspection")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"wrote {path}")
        print(f"  image_checksum={payload['checksum']} "
              f"allocation_checksum={payload['allocation_checksum']} "
              f"n_images={payload['n_images']}")
        print(f"  train={payload['split']['train']} val={payload['split']['val']} "
              f"test={payload['split']['test']}")


if __name__ == "__main__":
    main()

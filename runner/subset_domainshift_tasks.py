"""Create a nested CIFAR domain-shift meta-training-task subset.

The held-out superclass split and every image stream remain unchanged.  A deterministic
subset of the existing training fine classes keeps the ``train`` label; omitted training
classes are labelled ``unused`` and therefore cannot be sampled by the training loader.
Validation and test classes are copied byte-for-byte from the parent artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parent")
    ap.add_argument("--fraction", type=float, required=True, choices=(0.25, 0.5))
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    parent_path = a.parent if os.path.isabs(a.parent) else os.path.join(_ROOT, a.parent)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(_ROOT, a.out)
    if os.path.exists(out_path):
        raise SystemExit(f"refusing to overwrite existing split: {out_path}")

    with open(parent_path, encoding="utf-8") as f:
        payload = json.load(f)
    if "classes" not in payload or "superclass_split" not in payload:
        raise SystemExit(f"not a CIFAR domain-shift split: {parent_path}")

    train_ids = sorted(int(fid) for fid, d in payload["classes"].items()
                       if d["split"] == "train")
    val_before = sorted(int(fid) for fid, d in payload["classes"].items()
                        if d["split"] == "val")
    test_before = sorted(int(fid) for fid, d in payload["classes"].items()
                         if d["split"] == "test")
    n_keep = max(1, int(math.floor(len(train_ids) * a.fraction)))
    # Stratify over the already-disjoint training superclasses.  A flat draw can remove
    # all five fine classes from one superclass, confounding "number of tasks" with a
    # narrower semantic family.  Round-robin over independently shuffled within-group
    # lists keeps coverage as even as the requested total permits.
    rng = random.Random(a.seed)
    by_coarse: dict[int, list[int]] = {}
    for fid in train_ids:
        by_coarse.setdefault(int(payload["classes"][str(fid)]["coarse_id"]), []).append(fid)
    groups = sorted(by_coarse)
    rng.shuffle(groups)
    for ids in by_coarse.values():
        rng.shuffle(ids)
    keep: set[int] = set()
    round_idx = 0
    while len(keep) < n_keep:
        progressed = False
        for coarse in groups:
            ids = by_coarse[coarse]
            if round_idx < len(ids) and len(keep) < n_keep:
                keep.add(ids[round_idx])
                progressed = True
        if not progressed:
            break
        round_idx += 1

    out = dict(payload)
    out["classes"] = {fid: dict(d) for fid, d in payload["classes"].items()}
    for fid in train_ids:
        if fid not in keep:
            out["classes"][str(fid)]["split"] = "unused"
    out["task_subset"] = {
        "builder": "subset_domainshift_tasks.py",
        "parent": os.path.basename(parent_path),
        "meta_train_fraction": a.fraction,
        "meta_train_subset_seed": a.seed,
        "full_train_task_count": len(train_ids),
        "selected_train_fine_ids": sorted(keep),
        "omitted_train_fine_ids": sorted(set(train_ids) - keep),
    }

    val_after = sorted(int(fid) for fid, d in out["classes"].items()
                       if d["split"] == "val")
    test_after = sorted(int(fid) for fid, d in out["classes"].items()
                        if d["split"] == "test")
    if val_after != val_before or test_after != test_before:
        raise SystemExit("validation/test tasks changed while constructing the subset")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))

    coarse_covered = sorted({out["classes"][str(fid)]["coarse_id"] for fid in keep})
    print(f"parent training tasks: {len(train_ids)}")
    print(f"selected {100 * a.fraction:.0f}%: {len(keep)} fine classes")
    print(f"training superclasses still represented: {len(coarse_covered)}/"
          f"{len(payload['superclass_split']['train'])}")
    print(f"validation/test preserved: {len(val_after)}/{len(test_after)}")
    print(f"written: {os.path.relpath(out_path, _ROOT)}")


if __name__ == "__main__":
    main()

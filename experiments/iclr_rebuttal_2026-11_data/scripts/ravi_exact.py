"""Exact Ravi & Larochelle miniImageNet selection from the ILSVRC-2012 train listing, and a
filename-level comparison with the provisional timm copy.

Rule (yaoyao-liu/mini-imagenet-tools, mini_imagenet_generator.py): for each class, list its train
files and sort them by the integer after the last underscore; a CSV name such as
n0153282900000005.jpg selects entry int(name[dot-4:dot]) - 1 of that order (1-based index).

Usage: python -I ravi_exact.py <listing_csv> <ravi_csv_dir> <timm_images_csv> <out_csv> <out_json>
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    listing, ravi_dir, timm_csv, out_csv, out_json = map(Path, sys.argv[1:6])
    by_cls = defaultdict(list)
    with listing.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                by_cls[r["wnid"]].append(r)
    assert sum(len(v) for v in by_cls.values()) == 1281167, "ILSVRC-2012 train has 1,281,167 images"
    assert len(by_cls) == 1000
    rows, per_split = [], {}
    for s in ("train", "val", "test"):
        names = list(csv.DictReader((ravi_dir / f"{s}.csv").open(encoding="utf-8")))
        per_split[s] = len(names)
        for r in names:
            wn, fn = r["label"], r["filename"]
            assert fn.startswith(wn)
            files = by_cls[wn]
            ids = [int(x["filename"][x["filename"].rfind("_") + 1:x["filename"].rfind(".")]) for x in files]
            assert len(set(ids)) == len(ids), f"duplicate image ids in {wn}"
            order = sorted(range(len(ids)), key=ids.__getitem__)
            idx = int(fn[fn.index(".") - 4:fn.index(".")])
            assert 1 <= idx <= len(files), (fn, len(files))
            src = files[order[idx - 1]]
            rows.append({"csv_name": fn, "wnid": wn, "ravi_split": s, "filename": src["filename"],
                         "shard": src["shard"], "row": src["row"]})
    assert len({r["filename"] for r in rows}) == len(rows) == 60000, "selection is not 60,000 distinct images"

    timm = defaultdict(set)
    with timm_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            timm[r["wnid"]].add(r["path"])
    sel = defaultdict(set)
    for r in rows:
        sel[r["wnid"]].add(r["filename"])
        r["in_timm"] = r["filename"] in timm[r["wnid"]]
    per_class = {wn: {"overlap": len(sel[wn] & timm[wn]), "ravi_only": len(sel[wn] - timm[wn]),
                      "timm_only": len(timm[wn] - sel[wn])} for wn in sorted(sel)}
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    res = {"rule": __doc__.split("\n\n")[1], "csv_rows": per_split, "selected": len(rows),
           "same_filenames_as_timm": sum(v["overlap"] for v in per_class.values()),
           "ravi_only": sum(v["ravi_only"] for v in per_class.values()),
           "timm_only": sum(v["timm_only"] for v in per_class.values()),
           "classes_identical": sum(1 for v in per_class.values() if v["ravi_only"] == 0 and v["timm_only"] == 0),
           "per_class": per_class}
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=1))


if __name__ == "__main__":
    main()

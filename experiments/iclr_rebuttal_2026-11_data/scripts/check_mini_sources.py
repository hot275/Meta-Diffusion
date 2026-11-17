"""Compare the Ravi & Larochelle miniImageNet class split with a candidate mirror's class list.

Usage: python -I check_mini_sources.py <ravi_csv_dir> <mirror_readme.md>
"""
import csv
import re
import sys
from pathlib import Path

base, readme = Path(sys.argv[1]), Path(sys.argv[2])
rv = {}
for s in ("train", "val", "test"):
    rows = list(csv.DictReader((base / f"{s}.csv").open(encoding="utf-8")))
    w = sorted({r["label"] for r in rows})
    rv[s] = set(w)
    per = {sum(1 for r in rows if r["label"] == x) for x in w}
    print(s, len(rows), "images", len(w), "classes", "per-class counts", per)
allr = set().union(*rv.values())
assert len(allr) == 100 and sum(len(v) for v in rv.values()) == 100, "Ravi split is not 64/16/20 disjoint"
t = set(re.findall(r"'\d+': (n\d{8})", readme.read_text(encoding="utf-8")))
print("mirror classes", len(t), "overlap with Ravi", len(t & allr), {s: len(t & v) for s, v in rv.items()})

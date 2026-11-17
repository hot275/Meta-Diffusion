"""Independent checks of the frozen miniImageNet manifest through load_frozen (raises on failure)."""
import csv
import sys
from pathlib import Path

HERE = Path(sys.argv[1])
sys.path.insert(0, str(HERE))
from load_frozen import load_mini  # noqa: E402

man, c = load_mini()
ravi = {s: sorted({r["label"] for r in csv.DictReader(open(Path(sys.argv[2]) / f"{s}.csv"))})
        for s in ("train", "val", "test")}
assert man["split"] == ravi, "class split differs from the Ravi CSVs"
assert c["x72"].shape[1:] == (72, 72, 3) and c["x64"].shape[1:] == (64, 64, 3)
assert (c["x64"] == c["x72"][:, 4:68, 4:68]).all()
assert not any(i.startswith("test-") for i in c["ids"].tolist()), "ImageNet-val image in the cache"
seen = set()
for key, p in man["pools"].items():
    split, wn = key.split(":")
    assert wn in ravi[split]
    ids = [i for v in p.values() for i in v]
    assert len(ids) == len(set(ids)) and not (set(ids) & seen)
    seen |= set(ids)
    assert all(c["wnids"][c["row"][i]] == wn for i in ids)
    assert [len(p[k]) for k in ("source_support_pool", "source_query", "target_support_order", "target_query")] == [300, 50, 20, 100]
assert len(seen) == len(c["ids"]) == 60000 - man["duplicates"]["images_removed"]
print("miniImageNet manifest OK:", len(man["pools"]), "classes,", len(seen), "images; target_rest min",
      min(len(p["target_rest"]) for p in man["pools"].values()))

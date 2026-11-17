"""Independent checks of a generic manifest through load_frozen.load_relation (raises on failure).

Usage: python -I verify_generic.py <experiment_dir> <manifest_name>
"""
import csv
import sys
from pathlib import Path

HERE = Path(sys.argv[1]); sys.path.insert(0, str(HERE))
from load_frozen import load_relation  # noqa: E402

man, c = load_relation(sys.argv[2])
sp, cfg = man["split"], man["config"]
assert not (set(sp["train"]) & set(sp["val"]) or set(sp["train"]) & set(sp["test"]) or set(sp["val"]) & set(sp["test"]))
for d in c:
    assert (c[d]["x64"] == c[d]["x72"][:, 4:68, 4:68]).all()
cls_of = lambda d, i: c[d]["classes"][c[d]["row"][i]]  # noqa: E731
if cfg["mode"] == "relation":
    src, q = cfg["source"], cfg["q"]
    assert [len(sp["test"]), len(sp["val"])] == [cfg["split_sizes"]["test"], cfg["split_sizes"]["val"]]
    for rel, t in cfg["relations"].items():
        for which in ("val", "test"):
            for cl in sp[which]:
                p = man["pools"][rel][f"{which}:{cl}"]
                ids = [i for v in p.values() for i in v]
                assert len(ids) == len(set(ids))
                assert len(p["target_query"]) == q and len(p["target_support_order"]) == cfg["n_ts"]
                assert len(p["source_query"]) == cfg["n_sq"] and len(p["source_support_pool"]) >= cfg["n_sp_min"]
                assert all(cls_of(src, i) == cl for i in p["source_query"] + p["source_support_pool"])
                assert all(cls_of(t, i) == cl for i in p["target_query"] + p["target_support_order"] + p["target_rest"])
                first = next(iter(cfg["relations"]))
                assert p["source_support_pool"] == man["pools"][first][f"{which}:{cl}"]["source_support_pool"]
    rest = {rel: sorted(len(man["pools"][rel][f"test:{x}"]["target_rest"]) for x in sp["test"]) for rel in cfg["relations"]}
    print("test target_rest min/median/max:", {k: (v[0], v[len(v) // 2], v[-1]) for k, v in rest.items()})
else:
    (d,) = cfg["domains"]
    seen = set()
    for key, e in man["pools"].items():
        s, cl = key.split(":", 1)
        assert cl in sp[s]
        ids = [i for v in e.values() for i in v]
        assert len(ids) == len(set(ids)) and not (seen & set(ids)) and all(cls_of(d, i) == cl for i in ids)
        seen |= set(ids)
    assert len(seen) == man["cache_images"]
sel = list(csv.DictReader(Path(man["selected_images_table"]["path"]).open(encoding="utf-8")))
assert len(sel) == man["cache_images"] == sum(len(c[d]["ids"]) for d in c)
for r in sel[::499]:
    assert str(c[r["domain"]]["ids"][int(r["npz_row"])]) == r["id"]
print(sys.argv[2], "OK:", {k: len(v) for k, v in sp.items()}, "classes;", {d: len(c[d]["ids"]) for d in c}, "images")

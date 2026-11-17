"""Independent checks of the frozen DomainNet manifest through load_frozen (raises on failure)."""
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(sys.argv[1]); sys.path.insert(0, str(HERE))
from load_frozen import load_domainnet  # noqa: E402

man, c = load_domainnet()
sp = man["split"]
assert [len(sp[k]) for k in ("train", "val", "test")] == [80, 10, 20]
assert not (set(sp["train"]) & set(sp["val"]) or set(sp["train"]) & set(sp["test"]) or set(sp["val"]) & set(sp["test"]))
n = man["train_nested"]
assert set(n["10"]) < set(n["20"]) < set(n["40"]) < set(n["80"]) == set(sp["train"])
q = man["pool_sizes"]["target_query"]
for d in c:
    assert (c[d]["x64"] == c[d]["x72"][:, 4:68, 4:68]).all()
held = sp["val"] + sp["test"]
for rel, t in (("R2C", "clipart"), ("R2P", "painting"), ("R2S", "sketch")):
    for which in ("val", "test"):
        for cls in sp[which]:
            p = man["pools"][rel][f"{which}:{cls}"]
            assert len(p["source_query"]) == 16 and len(p["source_support_pool"]) >= 64
            assert len(p["target_query"]) == q and len(p["target_support_order"]) == 20
            ids = [i for v in p.values() for i in v]
            assert len(ids) == len(set(ids))
            for k in ("source_query", "source_support_pool"):
                assert all(c["real"]["classes"][c["real"]["row"][i]] == cls for i in p[k])
            for k in ("target_query", "target_support_order", "target_rest"):
                assert all(c[t]["classes"][c[t]["row"][i]] == cls for i in p[k])
            assert p["source_support_pool"] == man["pools"]["R2C"][f"{which}:{cls}"]["source_support_pool"]
sel = list(csv.DictReader((HERE / "manifests" / "domainnet_selected_images.csv").open(encoding="utf-8")))
assert len(sel) == man["cache_images"] == sum(len(c[d]["ids"]) for d in c)
roles = Counter((r["class_split"], r["domain"], r["pool_role"]) for r in sel)
assert "MISSING" not in {r["pool_role"] for r in sel}
for r in sel[::997]:
    assert str(c[r["domain"]]["ids"][int(r["npz_row"])]) == r["id"]
print("DomainNet manifest OK; Q =", q, "; images per domain:", {d: len(c[d]["ids"]) for d in c})
print("test target_rest min per relation:",
      {rel: min(len(man["pools"][rel][f"test:{x}"]["target_rest"]) for x in sp["test"]) for rel in man["pools"]})
print("min usable counts over the 110 classes:",
      {d: min(v[d] for v in man["usable_counts"].values()) for d in ("real", "clipart", "painting", "sketch")})
print("eligible by Q:", man["eligible_classes_by_query_size"])

"""Generic manifest builder (same rules as domainnet_manifest.py / mini_build.py), driven by a JSON
config. Run with `python -I`. Refuses to overwrite a frozen manifest.

Duplicate rule (all modes): images grouped by bytes SHA-256 and by identical 256-bit dHash; a group
spanning more than one (class, domain) cell is removed whole; inside one cell only the first id is kept.

mode "relation" (DomainNet-like: one source domain, several target domains):
  eligible class : source >= n_sq + n_sp_min usable images and every target >= q + n_ts.
  split          : default_rng(seeds.split) permutes the sorted eligible classes; the first
                   split_sizes.test are test, the next split_sizes.val are val, the rest train.
  pools (val/test): rng = default_rng([seeds.pools, class_index]); source ids permuted ->
                   source_query (n_sq) + source_support_pool (rest); per target: target_query (q),
                   target_support_order (n_ts), target_rest (rest). Source pools shared by relations.
mode "single" (miniImageNet-like; relations are corruptions applied downstream):
  split          : given class -> split map; pools for every class with
                   rng = default_rng([seeds.pools, class_index]): source_support_pool, source_query,
                   target_support_order, target_query (fixed sizes), target_rest (rest, >= min_rest).

Usage: python -I relation_manifest_generic.py <config.json>
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    adir, cdir, mdir = Path(cfg["audit_dir"]), Path(cfg["cache_dir"]), Path(cfg["manifest_dir"])
    name = cfg["name"]
    out = mdir / f"{name}.json"
    if out.exists():
        raise FileExistsError(f"already frozen: {out}")
    doms = cfg["domains"]
    rows = []
    for d in doms:
        rows += list(csv.DictReader((adir / f"images_{d}.csv").open(encoding="utf-8")))
    ok = [r for r in rows if r["decode_ok"] == "True"]
    removed, dup = set(), {}
    # optional (config "target_pair_resolution": {"keep": A, "drop": B}): a group made only of images of
    # target domains A and B of ONE class keeps A's first copy and drops the B copies (target-target
    # duplicates; no source involvement). Every other group follows the rule above unchanged.
    tpr = cfg.get("target_pair_resolution")
    for key in ("sha256", "dhash256"):
        g = defaultdict(list)
        for r in ok:
            g[r[key]].append(r)
        cross = within = resolved = 0
        for m in g.values():
            if len(m) < 2:
                continue
            doms_m = {r["domain"] for r in m}
            if tpr and len({r["class"] for r in m}) == 1 and doms_m == {tpr["keep"], tpr["drop"]}:
                resolved += 1
                keep = sorted([r for r in m if r["domain"] == tpr["keep"]], key=lambda r: r["id"])
                removed.update(r["id"] for r in m if r["domain"] == tpr["drop"])
                removed.update(r["id"] for r in keep[1:])
            elif len({(r["class"], r["domain"]) for r in m}) > 1:
                cross += 1; removed.update(r["id"] for r in m)
            else:
                within += 1; removed.update(r["id"] for r in sorted(m, key=lambda r: r["id"])[1:])
        dup[key] = {"groups_crossing_cells_removed_whole": cross, "groups_within_one_cell_kept_first": within}
        if tpr:
            dup[key]["target_pair_groups_resolved"] = resolved
    dup["images_removed"] = len(removed)
    usable = [r for r in ok if r["id"] not in removed]
    cell = defaultdict(list)
    for r in usable:
        cell[(r["class"], r["domain"])].append(r["id"])
    for v in cell.values():
        v.sort()
    classes = sorted({r["class"] for r in rows})
    counts = {c: {d: len(cell[(c, d)]) for d in doms} for c in classes}
    sd = cfg["seeds"]
    pools, extra = {}, {}

    if cfg["mode"] == "relation":
        src, rels, q, n_sq, n_sp, n_ts = (cfg["source"], cfg["relations"], cfg["q"], cfg["n_sq"],
                                          cfg["n_sp_min"], cfg["n_ts"])
        targets = sorted(set(rels.values()))
        eligible = [c for c in classes if counts[c][src] >= n_sq + n_sp and all(counts[c][t] >= q + n_ts for t in targets)]
        failing = {c: counts[c] for c in classes if c not in eligible}
        ns = cfg["split_sizes"]
        assert len(eligible) > ns["test"] + ns["val"], f"only {len(eligible)} eligible"
        perm = np.random.default_rng(sd["split"]).permutation(eligible).tolist()
        split = {"test": sorted(perm[:ns["test"]]), "val": sorted(perm[ns["test"]:ns["test"] + ns["val"]]),
                 "train": sorted(perm[ns["test"] + ns["val"]:])}
        pools = {r: {} for r in rels}
        for which in ("val", "test"):
            for c in split[which]:
                rng = np.random.default_rng([sd["pools"], classes.index(c)])
                so = rng.permutation(cell[(c, src)]).tolist()
                s = {"source_query": so[:n_sq], "source_support_pool": so[n_sq:]}
                tg = {}
                for t in targets:
                    to = rng.permutation(cell[(c, t)]).tolist()
                    tg[t] = {"target_query": to[:q], "target_support_order": to[q:q + n_ts], "target_rest": to[q + n_ts:]}
                for rel, t in rels.items():
                    p = {**s, **tg[t]}
                    ids = [x for v in p.values() for x in v]
                    assert len(ids) == len(set(ids)) == counts[c][src] + counts[c][t]
                    assert len(p["target_query"]) == q and len(p["target_support_order"]) == n_ts
                    assert len(p["source_support_pool"]) >= n_sp
                    pools[rel][f"{which}:{c}"] = p
        extra = {"relations": {k: [src, v] for k, v in rels.items()}, "eligible_classes": len(eligible),
                 "failing_classes": failing,
                 "pool_sizes": {"source_query": n_sq, "source_support_pool_min": n_sp, "target_query": q,
                                "target_support_order": n_ts, "target_rest": "all remaining usable images (may be 0)"},
                 "train_image_ids": {f"{c}|{d}": cell[(c, d)] for c in split["train"] for d in doms}}
        chosen = set(eligible)
    else:
        sizes = cfg["pool_sizes"]                     # ordered list of [name, n]; target_rest = rest
        split_of = json.loads(Path(cfg["split_file"]).read_text(encoding="utf-8"))
        split = {s: sorted(c for c, v in split_of.items() if v == s) for s in ("train", "val", "test")}
        assert set(split_of) == set(classes), "split classes differ from audited classes"
        (d,) = doms
        for c in classes:
            ids = np.random.default_rng([sd["pools"], classes.index(c)]).permutation(cell[(c, d)]).tolist()
            e, k = {}, 0
            for nm, n in sizes:
                e[nm] = ids[k:k + n]; k += n
                assert len(e[nm]) == n, (c, nm, len(ids))
            e["target_rest"] = ids[k:]
            assert len(e["target_rest"]) >= cfg["min_rest"], (c, len(ids))
            pools[f"{split_of[c]}:{c}"] = e
        extra = {"pool_sizes": dict(sizes) | {"target_rest": f"rest (>= {cfg['min_rest']})"}}
        chosen = set(classes)

    s_all = [set(split[k]) for k in ("train", "val", "test")]
    assert not (s_all[0] & s_all[1] or s_all[0] & s_all[2] or s_all[1] & s_all[2])
    by_id = {r["id"]: r for r in usable}
    cache_files, n_img = {}, 0
    for d in doms:
        full = np.load(cdir / f"full72_{d}.npy", mmap_mode="r")
        ids = sorted(i for c in chosen for i in cell[(c, d)])
        idx = np.array([int(by_id[i]["row72"]) for i in ids])
        x72 = np.ascontiguousarray(full[idx])
        assert x72.shape == (len(ids), 72, 72, 3) and (x72.reshape(len(ids), -1).max(1) > 0).all()
        f = cdir / f"{name}_{d}_x72_x64.npz"
        np.savez(f, ids=np.array(ids), classes=np.array([by_id[i]["class"] for i in ids]),
                 x72=x72, x64=np.ascontiguousarray(x72[:, 4:68, 4:68]))
        cache_files[d] = {"path": str(f), "sha256": sha_file(f), "images": len(ids)}
        n_img += len(ids)
        for k, i in enumerate(ids):
            by_id[i]["_npz_row"] = k
        del x72
    role = {}
    for key, val in pools.items():
        for nm, mem in (val.items() if cfg["mode"] == "single" else ((n, m) for p in val.values() for n, m in p.items())):
            for i in mem:
                assert role.get(i, nm) == nm, i
                role[i] = nm
    splitof = {c: s for s, cs in split.items() for c in cs}
    sel = mdir / f"{name}_selected_images.csv"
    with sel.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "domain", "class", "class_split", "pool_role", "npz", "npz_row", "source_ref", "sha256"])
        for d in doms:
            for c in sorted(chosen):
                for i in cell[(c, d)]:
                    r = by_id[i]
                    rl = role.get(i, "train_class_image" if splitof[c] == "train" else "MISSING")
                    assert rl != "MISSING", i
                    w.writerow([i, d, c, splitof[c], rl, Path(cache_files[d]["path"]).name, r["_npz_row"],
                                r["source_ref"], r["sha256"]])
    man = {"name": name, "config": cfg, "config_sha256": sha_file(cfg_path), "rules": __doc__,
           "images_audited": len(rows), "decode_failures": len(rows) - len(ok), "duplicates": dup,
           "usable_images": len(usable), "usable_counts": {c: counts[c] for c in sorted(chosen)},
           "class_names": classes, "split": split, **extra,
           "cache": cache_files, "cache_images": n_img,
           "cache_note": ("x72 = OfficeHomeLoader stored view (bicubic short side to 72, centre crop); "
                          "x64 = x72[:, 4:68, 4:68]. uint8 HWC RGB."),
           "audit_sha256": {d: sha_file(adir / f"images_{d}.csv") for d in doms},
           "selected_images_table": {"path": str(sel), "sha256": sha_file(sel)},
           "pools": pools}
    out.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("images_audited", "decode_failures", "duplicates", "usable_images",
                                          "cache_images")} | {"split_sizes": {k: len(v) for k, v in split.items()},
                                                              "eligible": extra.get("eligible_classes")}, indent=1))
    print("test:", split["test"]); print("val:", split["val"])


if __name__ == "__main__":
    main()

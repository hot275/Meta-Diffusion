"""Freeze the DomainNet class-disjoint split, held-out pools and 64x64 cache (E3, E4).

Inputs: the four audit tables (domainnet_audit.py) and the full72 caches.
Run with `python -I`. Refuses to overwrite a frozen manifest.

Rules (fixed before any model sees the data):
  D1 exact duplicates  : images grouped by bytes SHA-256 over all four domains.
  D2 near duplicates   : images grouped by identical 256-bit dHash (17x16 grey, BILINEAR).
     A group (D1 or D2) whose members lie in more than one (class, domain) cell is removed
     entirely; inside one cell only the lexicographically first id is kept.
  Usable image         : in the cleaned lists, decodes, survives D1 and D2.
  Query size Q         : the largest Q in (50, 40, 30, 20) for which at least 110 classes are
                         eligible (benchmarks-session request: target_query as large as
                         eligibility allows; decided from image counts only).
  Eligible class       : Real >= 16 source_query + 64 source_support_pool = 80 usable images,
                         and Clipart, Painting, Sketch each >= Q target_query + 20 support.
  Split (seed 20261111): permutation of the sorted eligible classes; 20 test, 10 val, 80 train.
  Nested train subsets : second permutation (seed 20261112) of the sorted 80 training classes;
                         the first 10 / 20 / 40 / 80 classes.
  Held-out pools       : per val/test class, rng = default_rng([20261113, class_index]); Real ids
                         permuted -> source_query (16) + source_support_pool (rest); for each
                         target domain, ids permuted -> target_query (Q) + target_support_order
                         (exactly 20, so K_T <= 20) + target_rest (all remaining usable images:
                         never a scoring reference; for the abundant-support G1 coordinate and
                         the class evaluator). The Real pools are the same for all relations.
  Cap                  : none (see the estimate written into the manifest).
"""
from __future__ import annotations
import os

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DOMAINS = ("real", "clipart", "painting", "sketch")
TARGETS = ("clipart", "painting", "sketch")
REL = {"R2C": "clipart", "R2P": "painting", "R2S": "sketch"}
N_SQ, N_SP, N_TS = 16, 64, 20
Q_CHOICES = (50, 40, 30, 20)
SEED_SPLIT, SEED_NEST, SEED_POOL = 20261111, 20261112, 20261113
N_TEST, N_VAL, N_TRAIN = 20, 10, 80


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    audit_dir, cache_dir, man_dir = map(Path, sys.argv[1:4])
    out = man_dir / "domainnet_manifest.json"
    if out.exists():
        raise FileExistsError(f"already frozen: {out}")
    rows = []
    for d in DOMAINS:
        with (audit_dir / f"images_{d}.csv").open(encoding="utf-8") as f:
            rows += [r for r in csv.DictReader(f) if r["listed"] == "True"]
    ok = [r for r in rows if r["decode_ok"] == "True"]
    n_fail = len(rows) - len(ok)

    # D1 / D2 duplicate groups
    removed, dup_report = set(), {}
    for key in ("sha256", "dhash256"):
        groups = defaultdict(list)
        for r in ok:
            groups[r[key]].append(r)
        cross, within = 0, 0
        for g in groups.values():
            if len(g) < 2:
                continue
            cells = {(r["class"], r["domain"]) for r in g}
            if len(cells) > 1:
                cross += 1
                removed.update(r["id"] for r in g)
            else:
                within += 1
                removed.update(r["id"] for r in sorted(g, key=lambda r: r["id"])[1:])
        dup_report[key] = {"groups_crossing_cells_removed_whole": cross,
                           "groups_within_one_cell_kept_first": within}
    usable = [r for r in ok if r["id"] not in removed]
    dup_report["images_removed"] = len(removed)

    cell = defaultdict(list)
    for r in usable:
        cell[(r["class"], r["domain"])].append(r["id"])
    for v in cell.values():
        v.sort()
    classes = sorted({r["class"] for r in rows})
    assert len(classes) == 345
    counts = {c: {d: len(cell[(c, d)]) for d in DOMAINS} for c in classes}
    elig_by_q = {q: [c for c in classes if counts[c]["real"] >= N_SQ + N_SP
                     and all(counts[c][t] >= q + N_TS for t in TARGETS)] for q in Q_CHOICES}
    n_tq = next((q for q in Q_CHOICES if len(elig_by_q[q]) >= N_TEST + N_VAL + N_TRAIN), None)
    assert n_tq is not None, {q: len(v) for q, v in elig_by_q.items()}
    eligible = elig_by_q[n_tq]

    perm = np.random.default_rng(SEED_SPLIT).permutation(eligible).tolist()
    split = {"test": sorted(perm[:N_TEST]), "val": sorted(perm[N_TEST:N_TEST + N_VAL]),
             "train": sorted(perm[N_TEST + N_VAL:N_TEST + N_VAL + N_TRAIN])}
    unused = sorted(perm[N_TEST + N_VAL + N_TRAIN:])
    nest_order = np.random.default_rng(SEED_NEST).permutation(split["train"]).tolist()
    nested = {str(n): sorted(nest_order[:n]) for n in (10, 20, 40, 80)}
    for a, b in ((10, 20), (20, 40), (40, 80)):
        assert set(nested[str(a)]) < set(nested[str(b)])
    s_all = [set(v) for v in split.values()]
    assert not (s_all[0] & s_all[1] or s_all[0] & s_all[2] or s_all[1] & s_all[2])

    pools = {rel: {} for rel in REL}
    for which in ("val", "test"):
        for c in split[which]:
            rng = np.random.default_rng([SEED_POOL, classes.index(c)])
            so = rng.permutation(cell[(c, "real")]).tolist()
            src = {"source_query": so[:N_SQ], "source_support_pool": so[N_SQ:]}
            tgt = {}
            for t in TARGETS:
                to = rng.permutation(cell[(c, t)]).tolist()
                tgt[t] = {"target_query": to[:n_tq], "target_support_order": to[n_tq:n_tq + N_TS],
                          "target_rest": to[n_tq + N_TS:]}
            for rel, t in REL.items():
                p = {**src, **tgt[t]}
                assert len(p["source_support_pool"]) >= N_SP and len(p["source_query"]) == N_SQ
                assert len(p["target_support_order"]) == N_TS and len(p["target_query"]) == n_tq
                assert len(ids_all := [x for v in p.values() for x in v]) == \
                    counts[c]["real"] + counts[c][t], "every usable image of the class is in a pool"
                ids = [x for v in p.values() for x in v]
                assert len(ids) == len(set(ids)), f"pools overlap in {c} {rel}"
                assert not set(ids) & removed
                pools[rel][f"{which}:{c}"] = p
    for key in pools["R2C"]:
        assert all(pools[r][key]["source_query"] == pools["R2C"][key]["source_query"]
                   and pools[r][key]["source_support_pool"] == pools["R2C"][key]["source_support_pool"]
                   for r in REL)

    # 64x64 cache (+ the 72x72 stored view) for the 110 selected classes, per domain
    chosen = set(split["test"] + split["val"] + split["train"])
    cache_files, n_img = {}, 0
    by_id = {r["id"]: r for r in usable}
    for d in DOMAINS:
        full = np.load(cache_dir / f"full72_{d}.npy", mmap_mode="r")
        ids = sorted(i for c in chosen for i in cell[(c, d)])
        idx = np.array([int(by_id[i]["row72"]) for i in ids])
        x72 = np.ascontiguousarray(full[np.sort(idx)])[np.argsort(np.argsort(idx))]
        assert x72.shape == (len(ids), 72, 72, 3) and x72.dtype == np.uint8
        assert (x72.reshape(len(ids), -1).max(1) > 0).all(), "an all-zero cache row was never written"
        x64 = np.ascontiguousarray(x72[:, 4:68, 4:68])
        cls = np.array([by_id[i]["class"] for i in ids])
        f = cache_dir / f"domainnet_{d}_110cls_x72_x64.npz"
        np.savez(f, ids=np.array(ids), classes=cls, x72=x72, x64=x64)
        cache_files[d] = {"path": str(f), "sha256": sha_file(f), "images": len(ids)}
        n_img += len(ids)
        del x72, x64
        for row, i in enumerate(ids):
            by_id[i]["_npz_row"] = row

    # per-image table of the 110 selected classes: one row per image, with its pool role
    role = {}
    for rel, t in REL.items():
        for key, p in pools[rel].items():
            for name, members in p.items():
                for i in members:
                    assert role.get(i, name) == name, f"{i} has two roles"
                    role[i] = name
    sel = man_dir / "domainnet_selected_images.csv"
    with sel.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "domain", "class", "class_split", "pool_role", "npz", "npz_row",
                    "official_split", "sha256"])
        splitof = {c: s for s, cs in split.items() for c in cs}
        for d in DOMAINS:
            for c in sorted(chosen):
                for i in cell[(c, d)]:
                    r = by_id[i]
                    w.writerow([i, d, c, splitof[c],
                                role.get(i, "train_class_image" if splitof[c] == "train" else "MISSING"),
                                Path(cache_files[d]["path"]).name, r["_npz_row"],
                                r["official_split"], r["sha256"]])
    assert "MISSING" not in sel.read_text(encoding="utf-8")

    man = {
        "dataset": "DomainNet, cleaned release (images named in domainnet/txt lists)",
        "relations": {k: ["real", v] for k, v in REL.items()},
        "rules": __doc__,
        "seeds": {"split": SEED_SPLIT, "nested": SEED_NEST, "pools": SEED_POOL},
        "pool_sizes": {"source_query": N_SQ, "source_support_pool_min": N_SP,
                       "target_query": n_tq, "target_support_order": N_TS,
                       "target_rest": "all remaining usable images (may be 0)"},
        "eligible_classes_by_query_size": {str(q): len(v) for q, v in elig_by_q.items()},
        "selected_images_table": {"path": str(sel), "sha256": sha_file(sel)},
        "listed_images": len(rows), "decode_failures": n_fail, "duplicates": dup_report,
        "usable_images": len(usable), "eligible_classes": len(eligible),
        "class_names_345": classes, "split": split, "unused_eligible": unused,
        "train_nested": nested, "train_nested_order": nest_order,
        "usable_counts": {c: counts[c] for c in sorted(chosen)},
        "train_image_ids": {f"{c}|{d}": cell[(c, d)] for c in split["train"] for d in DOMAINS},
        "cap_per_class_domain": None,
        "cache": cache_files, "cache_images": n_img,
        "cache_note": ("x72 = OfficeHomeLoader stored view (bicubic short side to 72, centre "
                       "crop 72); training takes a random 64 crop + flip of x72 as _fetch does. "
                       "x64 = x72[:, 4:68, 4:68], the evaluation view. Both uint8 HWC RGB."),
        "image_root": os.path.join(os.environ.get("META_DIFF_DATA_ROOT", "data"), "domainnet", "extracted"),
        "audit_sha256": {d: sha_file(audit_dir / f"images_{d}.csv") for d in DOMAINS},
        "pools": pools,
    }
    out.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("listed_images", "decode_failures", "duplicates",
                                          "usable_images", "eligible_classes", "cache_images")}, indent=1))
    print("test:", split["test"]); print("val:", split["val"])


if __name__ == "__main__":
    main()

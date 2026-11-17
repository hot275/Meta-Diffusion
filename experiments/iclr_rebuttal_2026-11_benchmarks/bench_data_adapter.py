"""Adapter from the data preparation's frozen manifests to this folder's ImageTable and pools.

The the data preparation (experiments/iclr_rebuttal_2026-11_data) freezes the split, the held-out
pools and the x72/x64 caches; `load_frozen.py` there asserts every checksum before it returns
arrays. This adapter imports that loader and never re-draws a split or a pool. It derives the
pool layout of bench_common.freeze_pools from the frozen pools deterministically:

    source_query          the frozen source_query (16)
    source_support_pool   the first 64 of the frozen source_support_pool (episodes draw 16)
    target_query          the frozen target_query (Q images)
    target_support_order  the frozen target_support_order (20; K_T = 1/5/20)
    g1_extra              the first half of the frozen target_rest (G1 abundant support)
    evaluator             the second half of target_rest, plus the source_support_pool beyond
                          its first 64: the class evaluator's training images, never
                          conditioned on and never a scoring reference
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402

DOMAINNET_DOMAINS = ("real", "clipart", "painting", "sketch")
DOMAINNET_REL = {"clipart": "R2C", "painting": "R2P", "sketch": "R2S"}
# generic relation manifests (load_frozen.load_relation): name -> (manifest, source, {target: relation key})
RELATION_SETS = {
    "nico": ("nico_outdoor_v1", "outdoor", {"dim": "O2D", "autumn": "O2A"}),
    "e6": ("e6_imagenet_v1", "imagenet_photo", {"imagenet_r": "P2R", "imagenet_sketch": "P2S"}),
}


def _frozen():
    sys.path.insert(0, str(bc.DATA_DIR))
    import load_frozen
    return load_frozen


def load(name: str):
    if name == "domainnet":
        return _domainnet()
    if name == "miniimagenet":
        return _mini()
    if name in RELATION_SETS:
        return _relation_set(name)
    raise NotImplementedError(f"no adapter for {name} yet")


def _relation_set(name: str):
    """NICO++ (nico) and E6 (e6): one source domain, one relation per target domain, read
    from the data preparation's generic manifest. Training classes use exactly the manifest's
    train_image_ids (asserted), held-out classes its frozen pools."""
    manifest, source, rel = RELATION_SETS[name]
    lf = _frozen()
    man, cache = lf.load_relation(manifest)
    assert man["relations"] == {r: [source, t] for t, r in rel.items()}, man["relations"]
    domains = (source,) + tuple(rel)
    ims, ids, doms, labs = [], [], [], []
    for d in domains:
        z = cache[d]
        assert z["x72"].shape[1:] == (72, 72, 3) and z["x72"].dtype == np.uint8
        assert np.array_equal(z["x64"][:3], z["x72"][:3, 4:68, 4:68]), "x64 is not the centre of x72"
        ims.append(z["x72"])
        ids += [str(i) for i in z["ids"].tolist()]
        doms += [d] * len(z["ids"])
        labs += [str(c) for c in z["classes"].tolist()]
    prov = dict(source="experiments/iclr_rebuttal_2026-11_data/load_frozen.py",
                manifest=manifest,
                manifest_sha256=bc.sha256_file(bc.DATA_DIR / "manifests" / f"{manifest}.json"),
                cache_sha256={d: e["sha256"] for d, e in man["cache"].items()},
                target_query=man["pool_sizes"]["target_query"])
    table = bc.ImageTable(name, np.concatenate(ims), np.array(ids), np.array(doms), np.array(labs),
                          {k: list(v) for k, v in man["split"].items()}, source, tuple(rel), prov)
    table.frozen_pools = man["pools"]
    table.rel_keys = dict(rel)
    assert len(set(table.ids.tolist())) == len(table.ids), "image ids are not unique across domains"
    for cls in table.split["train"]:
        for d in domains:
            got = set(table.ids[table.rows(cls, d)].tolist())
            assert got == set(man["train_image_ids"][f"{cls}|{d}"]), f"{cls}|{d}: cache differs from train_image_ids"
    if name == "e6":
        # WordNet ids only: CLIP zero-shot prompts carry no meaning, as on miniImageNet
        table.display_names = {}
    return table


# ---- miniImageNet: the CIFAR protocol's corruptions as stored target domains -------------

MINI_CORRUPTIONS = ("gaussian_blur", "gaussian_noise", "contrast")
MINI_SEVERITY = 3


def _corrupt_uint8(x72: np.ndarray, gids: np.ndarray, name: str) -> np.ndarray:
    """domains/corruptions.apply_corruption at severity 3 on the stored 72x72 view; noise is
    seeded by the image's row in the frozen cache, so every image always gets the same draw."""
    import torch
    from domains.corruptions import apply_corruption
    out = np.empty_like(x72)
    for i in range(0, len(x72), 512):
        x = torch.from_numpy(x72[i:i + 512]).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
        y = apply_corruption(x, name, MINI_SEVERITY, torch.from_numpy(gids[i:i + 512]).long())
        out[i:i + 512] = ((y.clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    return out


def _mini():
    """Source side (source_support_pool + source_query, 350 per class) stays clean; the target
    side (target_support_order + target_query + target_rest, about 250 per class) is stored
    once per corruption with the id suffix |<corruption>. Built once and cached in work/."""
    lf = _frozen()
    man, cache = lf.load_mini()
    prov = dict(source="experiments/iclr_rebuttal_2026-11_data/load_frozen.py",
                manifest_sha256=bc.sha256_file(bc.DATA_DIR / "manifests" / "miniimagenet_timm_v1.json"),
                cache_sha256=man["cache"]["pools_600"]["sha256"],
                corruptions=list(MINI_CORRUPTIONS), severity=MINI_SEVERITY,
                corruption_stage="applied to the stored 72x72 view, before the 64 crop")
    path = bc.WORK / "miniimagenet" / "table_corrupted.npz"
    ids0 = [str(i) for i in cache["ids"].tolist()]
    wn0 = [str(w) for w in cache["wnids"].tolist()]
    if not path.exists():
        side = {}
        for key, p in man["pools"].items():
            for i in list(p["source_support_pool"]) + list(p["source_query"]):
                side[i] = "clean"
            for i in list(p["target_support_order"]) + list(p["target_query"]) + list(p["target_rest"]):
                side[i] = "target"
        src = np.array([r for r, i in enumerate(ids0) if side.get(i) == "clean"])
        tgt = np.array([r for r, i in enumerate(ids0) if side.get(i) == "target"])
        assert len(src) + len(tgt) == len(ids0), "an image has no pool role"
        ims, ids, doms, labs = [cache["x72"][src]], [ids0[r] for r in src], ["clean"] * len(src), [wn0[r] for r in src]
        for cor in MINI_CORRUPTIONS:
            ims.append(_corrupt_uint8(cache["x72"][tgt], tgt, cor))
            ids += [f"{ids0[r]}|{cor}" for r in tgt]
            doms += [cor] * len(tgt)
            labs += [wn0[r] for r in tgt]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, images=np.concatenate(ims), ids=np.array(ids), domain=np.array(doms),
                 label=np.array(labs), provenance=np.array(repr(prov)))
    z = np.load(path)
    built = str(z["provenance"])           # the inputs the cached table was built from
    assert prov["cache_sha256"] in built and repr(list(MINI_CORRUPTIONS)) in built         and f"'severity': {MINI_SEVERITY}" in built, "cached corrupted table was built from other inputs"
    table = bc.ImageTable("miniimagenet", z["images"], z["ids"], z["domain"], z["label"],
                          {k: list(v) for k, v in man["split"].items()}, "clean", MINI_CORRUPTIONS, prov)
    table.frozen_pools = man["pools"]
    # the manifest names classes by WordNet id only, so CLIP zero-shot prompts carry no
    # meaning here: on miniImageNet only the linear probe (class_top1) is an instrument
    table.display_names = {}
    return table


def _derive_mini(table) -> dict:
    cap = bc.PROTOCOL["src_pool_cap"]
    out = {"dataset": table.name, "seed": "frozen by the data preparation", "protocol": bc.PROTOCOL,
           "spec": bc.DATASETS[table.name], "table_provenance": table.provenance, "pools": {},
           "evaluator_rows": {}, "short": {}, "derivation": __doc__}
    for which in ("val", "test"):
        for cls in table.split[which]:
            p = table.frozen_pools[f"{which}:{cls}"]
            ssp = list(p["source_support_pool"])
            out["pools"][f"{which}:{cls}"] = {"source_query": list(p["source_query"])[:16],
                                              "source_support_pool": ssp[:cap]}
            ev = ssp[cap:]
            rest = list(p["target_rest"])
            for c, cor in enumerate(table.targets):
                tag = lambda xs: [f"{i}|{cor}" for i in xs]
                out["pools"][f"{which}:{cls}:{c}"] = {
                    "target_query": tag(p["target_query"]),
                    "target_support_order": tag(p["target_support_order"]),
                    "g1_extra": tag(rest[: len(rest) // 2]), "evaluator": tag(rest[len(rest) // 2:])}
                ev += tag(rest[len(rest) // 2:])
            out["evaluator_rows"][f"{which}:{cls}"] = ev
    for key, p in out["pools"].items():
        for ids in p.values():
            for i in ids:
                assert i in table.id_to_row, f"{key}: {i} not in the table"
    return out


def _domainnet():
    lf = _frozen()
    man, cache = lf.load_domainnet()
    ims, ids, doms, labs = [], [], [], []
    for d in DOMAINNET_DOMAINS:
        z = cache[d]
        assert z["x72"].shape[1:] == (72, 72, 3) and z["x72"].dtype == np.uint8
        assert np.array_equal(z["x64"][:3], z["x72"][:3, 4:68, 4:68]), "x64 is not the centre of x72"
        ims.append(z["x72"])
        ids += [str(i) for i in z["ids"].tolist()]
        doms += [d] * len(z["ids"])
        labs += [str(c) for c in z["classes"].tolist()]
    # the dataset's own frozen manifest, not the registry (which changes as datasets are added)
    prov = dict(source="experiments/iclr_rebuttal_2026-11_data/load_frozen.py",
                manifest_sha256=bc.sha256_file(bc.DATA_DIR / "manifests" / "domainnet_manifest.json"),
                cache_sha256={d: e["sha256"] for d, e in man["cache"].items()},
                target_query=man["pool_sizes"]["target_query"])
    table = bc.ImageTable("domainnet", np.concatenate(ims), np.array(ids), np.array(doms),
                          np.array(labs), {k: list(v) for k, v in man["split"].items()},
                          "real", ("clipart", "painting", "sketch"), prov)
    table.train_nested = {int(k): list(v) for k, v in man["train_nested"].items()}
    table.frozen_pools = man["pools"]
    assert len(set(table.ids.tolist())) == len(table.ids)
    return table


def derive_pools(table) -> dict:
    """bench_common's pool layout, derived without any new randomness from the frozen pools."""
    if table.name == "miniimagenet":
        return _derive_mini(table)
    cap = bc.PROTOCOL["src_pool_cap"]
    out = {"dataset": table.name, "seed": "frozen by the data preparation", "protocol": bc.PROTOCOL,
           "spec": bc.DATASETS[table.name], "table_provenance": table.provenance, "pools": {},
           "evaluator_rows": {}, "short": {},
           "derivation": __doc__}
    rel_key = getattr(table, "rel_keys", None) or DOMAINNET_REL
    for which in ("val", "test"):
        for cls in table.split[which]:
            first = table.frozen_pools[rel_key[table.targets[0]]][f"{which}:{cls}"]
            for t in table.targets:
                p = table.frozen_pools[rel_key[t]][f"{which}:{cls}"]
                assert p["source_query"] == first["source_query"]
                assert p["source_support_pool"] == first["source_support_pool"]
            ssp = list(first["source_support_pool"])
            out["pools"][f"{which}:{cls}"] = {"source_query": list(first["source_query"]),
                                              "source_support_pool": ssp[:cap]}
            ev = ssp[cap:]
            for c, t in enumerate(table.targets):
                p = table.frozen_pools[rel_key[t]][f"{which}:{cls}"]
                rest = list(p["target_rest"])
                out["pools"][f"{which}:{cls}:{c}"] = {
                    "target_query": list(p["target_query"]),
                    "target_support_order": list(p["target_support_order"]),
                    "g1_extra": rest[: len(rest) // 2], "evaluator": rest[len(rest) // 2:]}
                ev += rest[len(rest) // 2:]
                if len(p["target_support_order"]) < bc.DATASETS[table.name]["k_pool"]:
                    out["short"][f"{which}:{cls}:{t}"] = len(p["target_support_order"])
            out["evaluator_rows"][f"{which}:{cls}"] = ev
    for key, p in out["pools"].items():
        for ids in p.values():
            for i in ids:
                assert i in table.id_to_row, f"{key}: {i} not in the cache"
    return out

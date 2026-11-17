"""Shared pieces of the ICLR 2027 rebuttal benchmark experiments (G1, E3, E4, E2).

One dataset is an ImageTable: uint8 images at 64x64 with an id, a domain and a class name
per row, plus a class-disjoint train/val/test split, one source domain and an ordered list
of target domains. Relation c is the index of the target domain in that list, so
z_tilde_T = A z_S + b_c with one shared A and one bias per target domain.

Nothing here edits a repository file. The training loop, the models, the transport and the
adaptation strategies are imported from the repository unchanged.

Protocol constants (frozen before any result was read):
    M_S = 16 source-support images per episode, drawn from a capped source pool
    training episodes: 16 source queries, 20 target queries, K_T = 10 target support,
        two accumulated noise draws (effective batch 64), as in the Office-Home runs
    held-out episodes: frozen per (split, class, relation) pools; K_T in {1, 5, 20} for
        the target-supported controls; the target-query pool is the scoring reference
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# OpenBLAS defaults to one thread per core; on this shared machine that makes a 440x440
# solve take 2 s instead of 3.5 ms (measured 2026-11-11). Every module here imports this
# one, so the limit holds for the coordinate predictors and the scorer's probes alike.
try:
    from threadpoolctl import threadpool_limits as _tpl
    _tpl(limits=1, user_api="blas")
except ImportError:                                      # pragma: no cover
    pass

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = HERE / "work"
DATA_DIR = REPO / "experiments" / "iclr_rebuttal_2026-11_data"
OFFICE_MIRROR = Path(os.environ.get("META_DIFF_DATA_ROOT", "data"), "officehome_mirror")
OFFICE_MANIFEST = (REPO / "experiments" / "meta_diffusion_officehome_crc" / "officehome"
                   / "manifests" / "officehome_manifest.json")
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
os.environ.setdefault("HF_HOME", str(REPO / ".hf-office-crc"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

POOL_SEED = 20261111
PROTOCOL = dict(
    image_size=64,
    m_s=16,                    # source-support images per episode
    n_src_query=16,            # training source queries
    n_tgt_query_train=20,      # training target queries
    k_train=10,                # training target support
    src_pool_cap=64,           # held-out source-support pool per class (episodes draw 16)
    k_eval=(1, 5, 20),         # target-supported controls
    k_pool=20,                 # held-out target-support order per (class, relation)
)
# Per-dataset relation layout and held-out target-query count. The query pool is the
# scoring reference, so it is as large as the smallest eligible class allows.
DATASETS = {
    # Smoke tests only: the frozen Office-Home 45/10/10 split, Real World as the source,
    # mirroring DomainNet's real -> {clipart, painting, sketch}. Never reported.
    # Product is the source and Art is left out because Office-Home is too small for
    # DomainNet's layout (Art has 16 images in its smallest training class).
    "officehome_smoke": dict(source="Product", targets=("Clipart", "Real World"),
                             n_query=10, k_pool=10, k_eval=(1, 5, 10)),
    # n_query is fixed by the data preparation's manifest (largest of 50/40/30/20 that leaves
    # 110 eligible classes); the pools are derived from its frozen pools, not re-drawn
    "domainnet": dict(source="real", targets=("clipart", "painting", "sketch"),
                      n_query=None, k_pool=20, k_eval=(1, 5, 20)),
    # E2: the CIFAR relations (blur, noise, contrast at severity 3) on clean miniImageNet
    # classes, stored as corrupted copies of each class's target-side images
    "miniimagenet": dict(source="clean", targets=("gaussian_blur", "gaussian_noise", "contrast"),
                         n_query=None, k_pool=20, k_eval=(1, 5, 20)),
    # E5: NICO++ contexts (manifest nico_outdoor_v1). The plan's Outdoor->Indoor and
    # Autumn->Winter do not exist in the public release; Dim and Autumn are the data
    # session's substitutes (DATA_STATUS.md)
    "nico": dict(source="outdoor", targets=("dim", "autumn"),
                 n_query=None, k_pool=20, k_eval=(1, 5, 20)),
    # E6: ImageNet-1K photographs -> ImageNet-R / ImageNet-Sketch (manifest e6_imagenet_v1,
    # variant B: ImageNet-R without the files it shares with ImageNet-Sketch)
    "e6": dict(source="imagenet_photo", targets=("imagenet_r", "imagenet_sketch"),
               n_query=None, k_pool=20, k_eval=(1, 5, 20)),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, p)


def center64(images: np.ndarray) -> np.ndarray:
    """The evaluation view of stored images: the centre 64x64 crop (a no-op at 64)."""
    s = PROTOCOL["image_size"]
    m = images.shape[1] - s
    assert m >= 0 and images.shape[1] == images.shape[2]
    return images[:, m // 2:m // 2 + s, m // 2:m // 2 + s] if m else images


def to_uint8(x) -> np.ndarray:
    """(N, 3, H, W) tensor in [-1, 1] -> (N, H, W, 3) uint8, rounded. Generated samples are
    stored and scored in this form, so a sample read back from disk scores identically."""
    import torch
    with torch.no_grad():
        y = ((x.detach().float().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return y.permute(0, 2, 3, 1).cpu().numpy()


# --------------------------------------------------------------------------------------
# The image table
# --------------------------------------------------------------------------------------

@dataclass
class ImageTable:
    name: str
    images: np.ndarray                  # (N, S, S, 3) uint8
    ids: np.ndarray                     # (N,) stable string id per image
    domain: np.ndarray                  # (N,) domain name
    label: np.ndarray                   # (N,) class name
    split: dict                         # {"train": [...], "val": [...], "test": [...]}
    source: str
    targets: tuple
    provenance: dict = field(default_factory=dict)
    _rows: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        assert self.images.dtype == np.uint8 and self.images.ndim == 4 and self.images.shape[-1] == 3
        n = len(self.images)
        assert len(self.ids) == len(self.domain) == len(self.label) == n
        assert len(set(self.ids.tolist())) == n, "image ids are not unique"
        tr, va, te = (set(self.split[k]) for k in ("train", "val", "test"))
        assert not (tr & va or tr & te or va & te), "class split is not disjoint"
        order = np.lexsort((self.ids, self.domain, self.label))
        for i in order:
            self._rows.setdefault((self.label[i], self.domain[i]), []).append(int(i))
        self._rows = {k: np.asarray(v) for k, v in self._rows.items()}
        self.id_to_row = {s: i for i, s in enumerate(self.ids.tolist())}

    @property
    def relation_names(self) -> list[str]:
        return [f"{self.source}->{t}" for t in self.targets]

    def rows(self, cls: str, dom: str) -> np.ndarray:
        """Row indices of one (class, domain), sorted by image id (deterministic order)."""
        return self._rows.get((cls, dom), np.zeros(0, dtype=int))

    def counts(self) -> dict:
        return {f"{c}|{d}": int(len(v)) for (c, d), v in sorted(self._rows.items())}


def _office_table(size: int = 72) -> ImageTable:
    """Office-Home from the local parquet mirror, short side resized to `size` (bicubic),
    centre-cropped, exactly as OfficeHomeLoader stores it (72 for 64x64 training: random
    64 crops in training, the centre 64 crop everywhere else). Cached as an npz in work/
    because decoding takes about a minute."""
    cache = WORK / "officehome_smoke" / f"table_{size}.npz"
    man = json.loads(OFFICE_MANIFEST.read_text(encoding="utf-8"))
    if not cache.exists():
        import pyarrow.parquet as pq
        from PIL import Image
        ims, ids, doms, labs = [], [], [], []
        for shard in sorted(OFFICE_MIRROR.glob("*.parquet")):
            recs = pq.read_table(shard, columns=["image", "domain", "label"]).to_pylist()
            for row, rec in enumerate(recs):
                im = Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB")
                w, h = im.size
                s = size / min(w, h)
                im = im.resize((max(size, round(w * s)), max(size, round(h * s))),
                               Image.Resampling.BICUBIC)
                left, top = (im.width - size) // 2, (im.height - size) // 2
                ims.append(np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.uint8))
                ids.append(f"{shard.name}:{row}")
                doms.append(rec["domain"])
                labs.append(man["class_names"][int(rec["label"])])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, images=np.stack(ims), ids=np.array(ids), domain=np.array(doms),
                 label=np.array(labs))
    z = np.load(cache)
    spec = DATASETS["officehome_smoke"]
    return ImageTable("officehome_smoke", z["images"], z["ids"], z["domain"], z["label"],
                      {k: list(v) for k, v in man["split"].items()}, spec["source"],
                      tuple(spec["targets"]),
                      dict(manifest=str(OFFICE_MANIFEST), manifest_sha256=sha256_file(OFFICE_MANIFEST),
                           cache=str(cache)))


def _data_session_table(name: str) -> ImageTable:
    """A table written by the data preparation (experiments/iclr_rebuttal_2026-11_data).

    The adapter is filled in once DATA_STATUS.md fixes the file layout; until then it
    refuses rather than guessing.
    """
    from bench_data_adapter import load as _load          # written against DATA_STATUS.md
    return _load(name)


def load_table(name: str) -> ImageTable:
    if name == "officehome_smoke":
        return _office_table()
    return _data_session_table(name)


# --------------------------------------------------------------------------------------
# Frozen held-out pools
# --------------------------------------------------------------------------------------

def pools_path(name: str) -> Path:
    return WORK / name / "pools.json"


def freeze_pools(table: ImageTable) -> dict:
    """Held-out pools, frozen once per dataset before any training.

    Per (split in {val, test}, class):
        source_query        16 source images (kept for symmetry; zero-target routes never read them)
        source_support_pool up to 64 source images; each episode draws M_S = 16
    Per (split, class, relation):
        target_query        n_query target images: the scoring reference
        target_support_order 20 target images; K_T = 1/5/20 take a per-repeat permutation
        g1_extra            half of the remaining target images: added to target_support_order
                            for the G1 abundant-support coordinate
        evaluator           the other half: trains the class evaluator, never scored
    Remaining source images of a held-out class also train the class evaluator.
    """
    spec = DATASETS[table.name]
    nq, kp = spec["n_query"], spec["k_pool"]
    out = {"dataset": table.name, "seed": POOL_SEED, "protocol": PROTOCOL, "spec": spec,
           "table_provenance": table.provenance, "pools": {}, "evaluator_rows": {},
           "short": {}}
    for si, which in enumerate(("val", "test")):
        for ci, cls in enumerate(table.split[which]):
            src = table.ids[table.rows(cls, table.source)]
            rng = np.random.default_rng([POOL_SEED, si, ci, 0])
            so = rng.permutation(src).tolist()
            cap = PROTOCOL["n_src_query"] + PROTOCOL["src_pool_cap"]
            sp = {"source_query": so[:16], "source_support_pool": so[16:cap]}
            ev = so[cap:]
            if len(sp["source_support_pool"]) < PROTOCOL["m_s"]:
                out["short"][f"{which}:{cls}:source"] = len(src)
            out["pools"][f"{which}:{cls}"] = sp
            for c, dom in enumerate(table.targets):
                tgt = table.ids[table.rows(cls, dom)]
                rng = np.random.default_rng([POOL_SEED, si, ci, c + 1])
                to = rng.permutation(tgt).tolist()
                rest = to[nq + kp:]
                p = {"target_query": to[:nq], "target_support_order": to[nq:nq + kp],
                     "g1_extra": rest[: len(rest) // 2], "evaluator": rest[len(rest) // 2:]}
                if len(p["target_query"]) < nq or len(p["target_support_order"]) < kp:
                    out["short"][f"{which}:{cls}:{dom}"] = len(tgt)
                out["pools"][f"{which}:{cls}:{c}"] = p
                ev += p["evaluator"]
            out["evaluator_rows"][f"{which}:{cls}"] = ev
    # disjointness, checked as assertions that raise
    for key, p in out["pools"].items():
        if key.count(":") == 2:
            parts = [set(p[k]) for k in ("target_query", "target_support_order", "g1_extra", "evaluator")]
            for i in range(4):
                for j in range(i + 1, 4):
                    assert not parts[i] & parts[j], key
        else:
            assert not set(p["source_query"]) & set(p["source_support_pool"]), key
    for which in ("val", "test"):
        for cls in table.split[which]:
            used = set(out["pools"][f"{which}:{cls}"]["source_query"]) | set(
                out["pools"][f"{which}:{cls}"]["source_support_pool"])
            for c in range(len(table.targets)):
                p = out["pools"][f"{which}:{cls}:{c}"]
                used |= set(p["target_query"]) | set(p["target_support_order"]) | set(p["g1_extra"])
            assert not used & set(out["evaluator_rows"][f"{which}:{cls}"]), f"{which}:{cls}"
    return out


def load_pools(table: ImageTable, create: bool = False) -> dict:
    p = pools_path(table.name)
    if not p.exists():
        if not create:
            raise FileNotFoundError(f"pools not frozen yet: {p}")
        if getattr(table, "frozen_pools", None) is not None:
            from bench_data_adapter import derive_pools     # the data preparation froze them
            write_json(p, derive_pools(table))
        else:
            write_json(p, freeze_pools(table))
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["table_provenance"] == table.provenance, "pools were frozen on a different table"
    if d["short"]:
        raise AssertionError(f"held-out pools short of protocol: {d['short']}")
    return d


# --------------------------------------------------------------------------------------
# Episodes
# --------------------------------------------------------------------------------------

def make_loader_class():
    """Built lazily so that importing this module does not import torch."""
    import torch
    from episodes.officehome import OfficeBatch

    class RelationLoader:
        """Episodes of one ImageTable with len(targets) relations sharing one source domain.

        Training episodes resample pools from every image of a training class, as the
        Office-Home loader does; held-out episodes read the frozen pools. Images live on
        the device once and are shared between loaders (`share_images_with`).
        """

        def __init__(self, table: ImageTable, which: str, device, pools: dict | None = None,
                     classes: list[str] | None = None, seed: int = 0, n_query_eval: int = 20):
            self.table, self.which = table, which
            self.device = torch.device(device)
            self.fids = list(classes if classes is not None else table.split[which])
            assert set(self.fids) <= set(table.split[which]), "loader classes left their split"
            self.n_rel = len(table.targets)
            self.rng = np.random.default_rng(seed)
            self.k_shots = (PROTOCOL["k_train"],)
            self.frozen = None if pools is None else pools["pools"]
            self.n_query_eval = n_query_eval
            self.images = None
            if which == "train":
                # fewer than 30 target images leaves a training episode short of K_T = 10
                # (recorded, as for Office-Home P2R); fewer than 21 leaves it no support
                short = {f"{c}|{d}": len(table.rows(c, d)) for c in self.fids for d in table.targets
                         if len(table.rows(c, d)) < 30}
                short.update({f"{c}|{table.source}": len(table.rows(c, table.source)) for c in self.fids
                              if len(table.rows(c, table.source)) < 32})
                self.short = short
                assert all(v >= 21 for v in short.values()), f"training class too small: {short}"
            elif self.frozen is None:
                raise ValueError("held-out loaders need the frozen pools")

        def to_device(self):
            """The image store stays in host memory (a DomainNet store is about 1.7 GB and
            two training jobs would each hold a copy); only each batch moves to the device."""
            if self.images is None:
                self.images = torch.from_numpy(np.ascontiguousarray(self.table.images))
            return self

        def share_images_with(self, other: "RelationLoader"):
            self.images = other.to_device().images
            return self

        def fetch_rows(self, rows, augment: bool = False):
            self.to_device()
            idx = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=self.images.device)
            x = self.images.index_select(0, idx).to(self.device, non_blocking=True).permute(0, 3, 1, 2)
            size = PROTOCOL["image_size"]
            margin = x.shape[-1] - size
            if augment and margin:
                oy, ox = int(self.rng.integers(margin + 1)), int(self.rng.integers(margin + 1))
            else:
                oy = ox = margin // 2
            x = x[:, :, oy:oy + size, ox:ox + size]
            if augment and self.rng.random() < .5:
                x = x.flip(-1)
            return x.float().div_(127.5).sub_(1.0)

        def fetch(self, ids, augment: bool = False):
            return self.fetch_rows([self.table.id_to_row[s] for s in ids], augment)

        def episode_pools(self, cls: str, c: int) -> dict:
            if self.which == "train":
                t = self.table
                src = t.ids[t.rows(cls, t.source)]
                tgt = t.ids[t.rows(cls, t.targets[c])]
                so, to = self.rng.permutation(src).tolist(), self.rng.permutation(tgt).tolist()
                nq = PROTOCOL["n_tgt_query_train"]
                return {"source_query": so[:16], "source_support_pool": so[16:],
                        "target_query": to[:nq], "target_support_order": to[nq:]}
            p = dict(self.frozen[f"{self.which}:{cls}"])
            p.update(self.frozen[f"{self.which}:{cls}:{c}"])
            return p

        def sample(self, k_shot=None, condition=None, relation=None):
            cls = condition or self.fids[int(self.rng.integers(len(self.fids)))]
            c = int(relation) if relation is not None else int(self.rng.integers(self.n_rel))
            k = int(k_shot if k_shot is not None else self.k_shots[0])
            p = self.episode_pools(cls, c)
            ss = self.rng.choice(p["source_support_pool"], PROTOCOL["m_s"], replace=False).tolist()
            ts = p["target_support_order"][:k]
            tq = p["target_query"][: (PROTOCOL["n_tgt_query_train"] if self.which == "train"
                                      else self.n_query_eval)]
            aug = self.which == "train"
            return OfficeBatch(
                self.fetch(ss, aug), self.fetch(p["source_query"], aug), self.fetch(ts, aug),
                self.fetch(tq, aug), torch.tensor(c, device=self.device, dtype=torch.long),
                {"condition": cls, "relation": c, "k": len(ts), "k_requested": k,
                 "split": self.which, "source_support_ids": ss,
                 "source_query_ids": list(p["source_query"]), "target_support_ids": list(ts),
                 "target_query_ids": list(tq)})

        def sample_many(self, n, k_shot=None):
            return [self.sample(k_shot) for _ in range(n)]

        def __len__(self):
            return len(self.fids) * self.n_rel

    return RelationLoader


def train_class_subset(table: ImageTable, n: int | None) -> list[str]:
    """E4: the first n classes of one seeded permutation of the training classes, so the
    subsets are nested (10 within 20 within 40 within all)."""
    classes = list(table.split["train"])
    if n is None or n >= len(classes):
        return classes
    nested = getattr(table, "train_nested", None)
    if nested is not None:                       # frozen by the data preparation
        assert n in nested, f"no frozen nested subset of size {n}"
        assert set(nested[n]) <= set(classes)
        return [c for c in classes if c in set(nested[n])]
    order = np.random.default_rng([POOL_SEED, 4]).permutation(len(classes))
    return [classes[i] for i in sorted(order[:n])]


# --------------------------------------------------------------------------------------
# Held-out evaluation episodes (shared with the baseline experiments)
# --------------------------------------------------------------------------------------

def episode_seed(class_index: int, relation: int, repeat: int) -> int:
    return 4321 + 1000 * class_index + 100 * relation + repeat


def eval_episodes(table: ImageTable, pools: dict, which: str, repeats: int,
                  classes: list[str] | None = None) -> list[dict]:
    """The held-out episodes, identical for every method and every session.

    For class y, repeat r: one M_S = 16 source-support draw, shared by the three relations,
    so the source coordinate of (y, r) is the same whichever target is requested. The
    K_T-shot target support of (y, c, r) is the first K_T images of a per-repeat
    permutation of the 20-image support order (nested in K_T). The wrong-source partner is
    the next class in split order, with the same repeat and relation.
    """
    cls_all = list(table.split[which])
    sel = cls_all if classes is None else [c for c in cls_all if c in classes]
    out = []
    for cls in sel:
        ci = cls_all.index(cls)
        partner = cls_all[(ci + 1) % len(cls_all)]
        sp = pools["pools"][f"{which}:{cls}"]
        for r in range(repeats):
            rng = np.random.default_rng([POOL_SEED, 7, ci, r])
            ss = rng.choice(sp["source_support_pool"], PROTOCOL["m_s"], replace=False).tolist()
            for c, dom in enumerate(table.targets):
                tp = pools["pools"][f"{which}:{cls}:{c}"]
                perm = np.random.default_rng([POOL_SEED, 8, ci, c, r]).permutation(
                    len(tp["target_support_order"]))
                order = [tp["target_support_order"][i] for i in perm]
                out.append(dict(
                    episode_id=f"{table.name}:{which}:{cls}:{dom}:r{r}", dataset=table.name,
                    split=which, class_name=cls, class_index=ci, relation=c, target_domain=dom,
                    source_domain=table.source, repeat=r, seed=episode_seed(ci, c, r),
                    source_support_ids=ss, target_query_ids=list(tp["target_query"]),
                    target_support_order=order, partner_class=partner))
    return out

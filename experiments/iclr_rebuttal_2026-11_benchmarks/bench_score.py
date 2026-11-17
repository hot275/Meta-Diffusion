"""The frozen scorer for the benchmark experiments, importable by any session.

    import sys; sys.path.insert(0, r"<repo>\\experiments\\iclr_rebuttal_2026-11_benchmarks")
    from bench_score import Scorer
    sc = Scorer("domainnet", "test")                 # builds or loads the frozen evaluator
    eps = sc.episodes(repeats=4)                     # the shared held-out episodes
    row = sc.score(samples_uint8, eps[0]["class_name"], eps[0]["relation"])

`samples_uint8` is an (N, 64, 64, 3) uint8 RGB array (N = 96 in every run of this folder).
`relation` is the target-domain index (0, 1, 2 = clipart, painting, sketch on DomainNet) or
its name. The returned dict holds

    pixel_sw     sliced Wasserstein-2 between generated and real target-query pixels,
                 flattened 64x64x3 in [-1, 1], 256 random projections (CPU generator, seed 0)
    pixel_mmd    energy distance (energy MMD) on the same pixels, all generated vs all queries
    feat_sw      sliced Wasserstein-2 on DINOv2-small CLS features (L2-normalised, 384-d),
                 256 projections (CPU generator, seed 4321)
    feat_mmd     energy distance on the same features
    class_top1   requested-class top-1 of a frozen linear probe on CLIP ViT-B/32 image
                 features, N-way over the split's classes (calibration: `real_reference`)
    class_top1_zeroshot  the same with CLIP zero-shot text prototypes (secondary)
    target_share fraction classified as the requested target domain by a frozen DINOv2
                 logistic domain classifier over {source} + targets
    n_generated, n_query

Every image, generated or real, is scored from 64x64 uint8: bicubic upsampling to 224 on
the GPU, then the model's own normalisation. Real target queries therefore pass through
exactly the resolution bottleneck that generated samples do.

The class probe is trained on the held-out classes' `evaluator` images (pools.json): images
that no method ever conditions on and that are never a scoring reference. Its regularisation
is chosen by 5-fold cross-validation inside that pool. The domain classifier is trained on
training-class images only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
PIXEL_SEED, FEAT_SEED, N_PROJ = 0, 4321, 256
BOOT_SEED, N_BOOT = 20261020, 10000
DOMAIN_TRAIN_CAP = 40                 # training images per (class, domain) for the domain classifier


class Features:
    """Frozen DINOv2-small and CLIP ViT-B/32 feature extractors on 64x64 uint8 images."""

    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel, CLIPModel, CLIPTokenizer
        self.torch = torch
        self.d = torch.device(device)
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(self.d).eval()
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(self.d).eval()
        self.tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)

    def _prep(self, x, mean, std):
        t = self.torch
        x = t.as_tensor(np.ascontiguousarray(x)).to(self.d)
        assert x.dtype == t.uint8 and x.ndim == 4 and x.shape[-1] == 3, (x.dtype, x.shape)
        x = x.permute(0, 3, 1, 2).float().div(255.0)
        x = t.nn.functional.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        m = t.tensor(mean, device=self.d).view(1, 3, 1, 1)
        s = t.tensor(std, device=self.d).view(1, 3, 1, 1)
        return (x - m) / s

    def dino_feats(self, x, bs: int = 96) -> np.ndarray:
        t = self.torch
        out = []
        with t.inference_mode():
            for i in range(0, len(x), bs):
                h = self.dino(pixel_values=self._prep(x[i:i + bs], IMNET_MEAN, IMNET_STD)).last_hidden_state[:, 0]
                out.append(t.nn.functional.normalize(h.float(), dim=1).cpu())
        return t.cat(out).numpy()

    def clip_feats(self, x, bs: int = 96) -> np.ndarray:
        t = self.torch
        out = []
        with t.inference_mode():
            for i in range(0, len(x), bs):
                h = self.clip.get_image_features(pixel_values=self._prep(x[i:i + bs], CLIP_MEAN, CLIP_STD))
                h = h.pooler_output if hasattr(h, "pooler_output") else h
                out.append(t.nn.functional.normalize(h.float(), dim=1).cpu())
        return t.cat(out).numpy()

    def clip_text(self, prompts: list[str]) -> np.ndarray:
        t = self.torch
        with t.inference_mode():
            tok = self.tok(prompts, return_tensors="pt", padding=True).to(self.d)
            h = self.clip.get_text_features(**tok)
            h = h.pooler_output if hasattr(h, "pooler_output") else h
            return t.nn.functional.normalize(h.float(), dim=1).cpu().numpy()


def _sw(a: np.ndarray, b: np.ndarray, seed: int) -> float:
    import torch
    from evaluation.metrics_analytic import sliced_wasserstein
    g = torch.Generator().manual_seed(seed)
    return float(sliced_wasserstein(torch.from_numpy(a).float(), torch.from_numpy(b).float(), N_PROJ, generator=g))


def _mmd(a: np.ndarray, b: np.ndarray) -> float:
    import torch
    from evaluation.metrics_analytic import energy_mmd
    return float(energy_mmd(torch.from_numpy(a).float(), torch.from_numpy(b).float()))


def pools_content_sha(pools: dict) -> str:
    """Checksum of what the evaluator depends on: the pools and evaluator images, not the
    provenance fields of pools.json."""
    import hashlib
    blob = json.dumps({"pools": pools["pools"], "evaluator_rows": pools["evaluator_rows"]}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def pixels(x_uint8: np.ndarray) -> np.ndarray:
    return (x_uint8.reshape(len(x_uint8), -1).astype(np.float32) / 127.5) - 1.0


class Scorer:
    """Frozen evaluator for one (dataset, held-out split). Built once, then cached."""

    def __init__(self, dataset: str, split: str = "test", device: str = "cuda", table=None,
                 rebuild: bool = False):
        assert split in ("val", "test")
        self.dataset, self.split = dataset, split
        self.table = table if table is not None else bc.load_table(dataset)
        self.pools = bc.load_pools(self.table)
        self.classes = list(self.table.split[split])
        self.targets = list(self.table.targets)
        self.feats = Features(device)
        self.dir = bc.WORK / dataset / "evaluator"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._build(rebuild)

    # ---- construction --------------------------------------------------------------
    def _images(self, ids) -> np.ndarray:
        """Stored images by id, in the 64x64 evaluation view (centre crop)."""
        return bc.center64(self.table.images[[self.table.id_to_row[s] for s in ids]])

    def _build(self, rebuild: bool) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        path = self.dir / f"evaluator_{self.split}.npz"
        meta_path = self.dir / f"evaluator_{self.split}.json"
        pools_sha = bc.sha256_file(bc.pools_path(self.dataset))
        content_sha = pools_content_sha(self.pools)
        if path.exists() and not rebuild:
            z = np.load(path)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "pools_content_sha256" not in meta:
                # built before pools.json carried the dataset manifest's own checksum: accept
                # it only if the file it was built on has the same pools as the current one
                v0 = bc.WORK / self.dataset / "pools_v0_registry_provenance.json"
                assert v0.exists() and bc.sha256_file(v0) == meta["pools_sha256"], "evaluator built on other pools"
                assert pools_content_sha(json.loads(v0.read_text(encoding="utf-8"))) == content_sha
                meta["pools_content_sha256"] = content_sha
                meta["pools_migrated_from"] = str(v0.name)
                bc.write_json(meta_path, meta)
            assert meta["pools_content_sha256"] == content_sha, "evaluator built on other pools"
            self.probe_W, self.probe_b = z["probe_W"], z["probe_b"]
            self.dom_W, self.dom_b = z["dom_W"], z["dom_b"]
            self.text = z["text"]
            self.meta = meta
            self._load_refs()
            return
        t0 = time.time()
        # class probe on the held-out classes' evaluator images
        X, y = [], []
        for ci, cls in enumerate(self.classes):
            ids = self.pools["evaluator_rows"][f"{self.split}:{cls}"]
            assert len(ids) >= 5, f"evaluator pool too small for {cls}: {len(ids)}"
            X.append(self.feats.clip_feats(self._images(ids)))
            y += [ci] * len(ids)
        X, y = np.concatenate(X), np.asarray(y)
        cv = StratifiedKFold(5, shuffle=True, random_state=12345)
        grid = {}
        for C in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
            grid[C] = float(cross_val_score(clf, X, y, cv=cv).mean())
        C = max(grid, key=grid.get)
        probe = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)
        # domain classifier on training-class images only
        doms = [self.table.source] + self.targets
        Xd, yd = [], []
        rng = np.random.default_rng([bc.POOL_SEED, 9])
        for cls in self.table.split["train"]:
            for di, dom in enumerate(doms):
                rows = self.table.rows(cls, dom)
                if len(rows) > DOMAIN_TRAIN_CAP:
                    rows = np.sort(rng.choice(rows, DOMAIN_TRAIN_CAP, replace=False))
                if len(rows):
                    Xd.append(self.feats.dino_feats(bc.center64(self.table.images[rows])))
                    yd += [di] * len(rows)
        Xd, yd = np.concatenate(Xd), np.asarray(yd)
        dom = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(Xd, yd)
        # zero-shot text prototypes, domain-agnostic template ensemble
        disp = getattr(self.table, "display_names", {}) or {}
        names = [str(disp.get(c, c)).replace("_", " ") for c in self.classes]
        templates = ("a photo of a {}.", "a drawing of a {}.", "a painting of a {}.",
                     "a sketch of a {}.", "a clipart image of a {}.")
        tf = self.feats.clip_text([tp.format(n) for n in names for tp in templates])
        tf = tf.reshape(len(names), len(templates), -1).mean(1)
        tf = tf / np.linalg.norm(tf, axis=1, keepdims=True)
        self.probe_W, self.probe_b = probe.coef_.astype(np.float32), probe.intercept_.astype(np.float32)
        self.dom_W, self.dom_b = dom.coef_.astype(np.float32), dom.intercept_.astype(np.float32)
        self.text = tf.astype(np.float32)
        np.savez(path, probe_W=self.probe_W, probe_b=self.probe_b, dom_W=self.dom_W,
                 dom_b=self.dom_b, text=self.text)
        self.meta = dict(dataset=self.dataset, split=self.split, classes=self.classes,
                         domains=doms, pools_sha256=pools_sha, pools_content_sha256=content_sha,
                         probe_C=C, probe_cv=grid,
                         probe_train_images=int(len(y)), domain_train_images=int(len(yd)),
                         probe_train_images_per_class={cls: int((y == i).sum()) for i, cls in enumerate(self.classes)},
                         build_seconds=time.time() - t0,
                         zero_shot_templates=list(templates),
                         preprocessing="64x64 uint8 -> bicubic 224 on GPU -> model normalisation")
        self._load_refs()
        self.meta["calibration"] = self.calibration()
        bc.write_json(meta_path, self.meta)

    def _load_refs(self) -> None:
        """Real target queries of every (class, relation): pixels and DINO features."""
        path = self.dir / f"refs_{self.split}.npz"
        if path.exists():
            z = np.load(path)
            self.ref_pix = {k[4:]: z[k] for k in z.files if k.startswith("pix:")}
            self.ref_dino = {k[5:]: z[k] for k in z.files if k.startswith("dino:")}
            self.ref_clip = {k[5:]: z[k] for k in z.files if k.startswith("clip:")}
            return
        self.ref_pix, self.ref_dino, self.ref_clip = {}, {}, {}
        for cls in self.classes:
            for c in range(len(self.targets)):
                key = f"{cls}:{c}"
                im = self._images(self.pools["pools"][f"{self.split}:{key}"]["target_query"])
                self.ref_pix[key] = im
                self.ref_dino[key] = self.feats.dino_feats(im)
                self.ref_clip[key] = self.feats.clip_feats(im)
        arrays = {f"pix:{k}": v for k, v in self.ref_pix.items()}
        arrays.update({f"dino:{k}": v for k, v in self.ref_dino.items()})
        arrays.update({f"clip:{k}": v for k, v in self.ref_clip.items()})
        np.savez(path, **arrays)

    # ---- scoring -------------------------------------------------------------------
    def _rel(self, relation) -> int:
        return relation if isinstance(relation, (int, np.integer)) else self.targets.index(relation)

    def _class_preds(self, clip_f: np.ndarray):
        return ((clip_f @ self.probe_W.T + self.probe_b).argmax(1), (clip_f @ self.text.T).argmax(1))

    def _domain_preds(self, dino_f: np.ndarray):
        return (dino_f @ self.dom_W.T + self.dom_b).argmax(1)

    def score(self, samples_uint8: np.ndarray, class_name: str, relation) -> dict:
        c = self._rel(relation)
        key = f"{class_name}:{c}"
        ci = self.classes.index(class_name)
        x = np.asarray(samples_uint8)
        assert x.dtype == np.uint8 and x.shape[1:] == (64, 64, 3), (x.dtype, x.shape)
        dino_f, clip_f = self.feats.dino_feats(x), self.feats.clip_feats(x)
        p_probe, p_zs = self._class_preds(clip_f)
        dom = self._domain_preds(dino_f)
        return dict(
            pixel_sw=_sw(pixels(x), pixels(self.ref_pix[key]), PIXEL_SEED),
            pixel_mmd=_mmd(pixels(x), pixels(self.ref_pix[key])),
            feat_sw=_sw(dino_f, self.ref_dino[key], FEAT_SEED),
            feat_mmd=_mmd(dino_f, self.ref_dino[key]),
            class_top1=float((p_probe == ci).mean()),
            class_top1_zeroshot=float((p_zs == ci).mean()),
            target_share=float((dom == c + 1).mean()),
            n_generated=int(len(x)), n_query=int(len(self.ref_pix[key])))

    def real_reference(self, class_name: str, relation) -> dict:
        """The same instruments on the real target queries: the calibration ceiling."""
        c = self._rel(relation)
        key = f"{class_name}:{c}"
        ci = self.classes.index(class_name)
        p_probe, p_zs = self._class_preds(self.ref_clip[key])
        dom = self._domain_preds(self.ref_dino[key])
        return dict(real_class_top1=float((p_probe == ci).mean()),
                    real_class_top1_zeroshot=float((p_zs == ci).mean()),
                    real_target_share=float((dom == c + 1).mean()))

    def calibration(self) -> dict:
        per = {}
        for cls in self.classes:
            for c, dom in enumerate(self.targets):
                per[f"{cls}|{dom}"] = self.real_reference(cls, c)
        out = {"chance_class": 1.0 / len(self.classes), "chance_domain": 1.0 / (1 + len(self.targets))}
        for c, dom in enumerate(self.targets):
            for m in ("real_class_top1", "real_class_top1_zeroshot", "real_target_share"):
                out[f"{dom}|{m}"] = float(np.mean([per[f"{cls}|{dom}"][m] for cls in self.classes]))
        # source-domain held-out accuracy of the domain classifier
        src = np.concatenate([self._images(self.pools["pools"][f"{self.split}:{cls}"]["source_query"])
                              for cls in self.classes])
        out["source_query_domain_accuracy"] = float((self._domain_preds(self.feats.dino_feats(src)) == 0).mean())
        out["per_class"] = per
        return out

    def episodes(self, repeats: int, classes: list[str] | None = None) -> list[dict]:
        return bc.eval_episodes(self.table, self.pools, self.split, repeats, classes)

    def source_images(self, episode: dict) -> np.ndarray:
        """The episode's M_S = 16 source-support images, (16, 64, 64, 3) uint8."""
        return self._images(episode["source_support_ids"])

    def target_support_images(self, episode: dict, k: int) -> np.ndarray:
        return self._images(episode["target_support_order"][:k])


# --------------------------------------------------------------------------------------
# Class-cluster bootstrap
# --------------------------------------------------------------------------------------

def class_boot(values_by_class: dict, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Mean over classes of the per-class mean, with a 95% percentile interval from
    resampling classes (the clusters) with replacement."""
    keys = sorted(values_by_class)
    vals = np.array([np.mean(values_by_class[k]) for k in keys], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(vals), size=(n_boot, len(vals)))
    b = vals[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(vals.mean()), lo=float(lo), hi=float(hi),
                resolved=bool(lo > 0 or hi < 0), n_classes=len(vals))

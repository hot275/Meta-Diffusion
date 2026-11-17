"""ICLR 2027 rebuttal, E4: Office-Home relations beyond Product->Clipart.

The frozen Product->Clipart protocol, applied unchanged to new source/target domains:
45/10/10 semantic split, 64x64 images, FiLM per block, linear transport, k = 16, M_S = 16,
16 source and 20 target queries per episode, K_T = 10 in training, effective batch 64
(two accumulated noise draws), AdamW 2e-4, EMA 0.999, seed 12345, 50,000 updates.

Relations, chosen because they are the ones the frozen protocol supports: Art has fewer
than 30 images in 6 of 10 held-out classes, and Real World has a held-out class with
only 30 images, too few to act as a source.
    C2P  Clipart -> Product      the reverse of the paper's relation, with large headroom
    P2R  Product -> Real World   photo to photo, little headroom (the GMM boundary case)

N7 (2026-11-12) adds the relation the frozen protocol cannot support, under a reduced
protocol that is reported as a deviation (PROTOCOL below):
    P2A  Product -> Art          photo to painting. Training keeps the frozen episode shape
                                 (16 + 20 queries, K_T = 10, effective batch 64) on the 29 of
                                 45 training classes with at least 30 Art images; held-out
                                 pools have 8 target queries and K_T <= 5.

Baseline budgets are those selected for Product->Clipart on its validation classes,
transferred without re-tuning. They are reported as such.

Subcommands:
    pools     freeze held-out source/target pools for one relation (before training)
    train     50k-update training run
    evaluate  test-class route matrix: DINO-SW, MMD, CLIP-65 identity, target-domain share
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "experiments" / "meta_diffusion_officehome_crc"
MANIFEST = ROOT / "officehome" / "manifests" / "officehome_manifest.json"
PC_METRICS = ROOT / "officehome" / "rerun_effective64" / "metrics"
RELATIONS = {"C2P": ("Clipart", "Product"), "P2R": ("Product", "Real World"),
             "P2A": ("Product", "Art"), "P2C": ("Product", "Clipart")}
# tgt_query: target queries per held-out pool; min_support: guaranteed held-out target support;
# k_eval: few-shot budgets scored; train_min_target: training classes need this many
# target-domain images (None: all training classes, as in the frozen protocol).
FROZEN = dict(tgt_query=20, min_support=10, k_eval=(1, 5, 10), train_min_target=None)
PROTOCOL = {"C2P": FROZEN, "P2R": FROZEN, "P2C": FROZEN,
            "P2A": dict(tgt_query=8, min_support=5, k_eval=(1, 5), train_min_target=30)}
# P2C is the submitted paper's relation: its meta model is the paper's checkpoint (never
# retrained here) and its held-out pools are the manifest's frozen pools, renamed.
PAPER_P2C = (ROOT / "officehome" / "rerun_effective64" / "checkpoints"
             / "officehome_film_linear_seed12345_eff64_step50000.pt")
META_CKPT = "office_{rel}_film_linear_seed12345_eff64_step50000.pt"
DIRECT_CKPT = "office_{rel}_direct_film_linear_seed12345_eff64_step50000.pt"
sys.path[:0] = [str(REPO), str(REPO / "scripts")]


def ckpt_path(rel: str, template: str) -> Path:
    if rel == "P2C" and template == META_CKPT:
        return PAPER_P2C
    return HERE / "work" / "checkpoints" / template.format(rel=rel)


def meta_log(rel: str) -> Path:
    """The training log of a relation's meta run (its step-1 line anchors the direct arm)."""
    if rel == "P2C":
        return PAPER_P2C.parent / "officehome_film_linear_seed12345_eff64_log.jsonl"
    return HERE / "work" / "checkpoints" / f"office_{rel}_film_linear_seed12345_eff64_log.jsonl"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_loader_class():
    from episodes.officehome import OfficeBatch, OfficeHomeLoader
    import torch

    class RelationOfficeLoader(OfficeHomeLoader):
        """OfficeHomeLoader with the domains as parameters; held-out pools come frozen."""
        src_dom = tgt_dom = None
        frozen = None
        train_classes = None          # reduced protocol only: the training classes kept
        k_eval = None

        def __init__(self, split, which, *args, **kwargs):
            super().__init__(split, which, *args, **kwargs)
            if which == "train" and self.train_classes is not None:
                self.fids = [c for c in self.fids if c in set(self.train_classes)]
                assert len(self.fids) == len(self.train_classes), "unknown training class"
            if which != "train" and self.k_eval is not None:
                self.k_shots = tuple(self.k_eval)

        def sample(self, k_shot=None, condition=None):
            cls = condition or self.fids[int(self.rng.integers(len(self.fids)))]
            k = int(k_shot if k_shot is not None else self.rng.choice(self.k_shots))
            if self.which == "train":
                label = self.split["class_names"].index(cls)
                src = [r[0] for r in self.records if r[1] == self.src_dom and r[2] == label]
                tgt = [r[0] for r in self.records if r[1] == self.tgt_dom and r[2] == label]
                so, to = self.rng.permutation(src).tolist(), self.rng.permutation(tgt).tolist()
                pools = {"source_query": so[:16], "source_support_pool": so[16:],
                         "target_query": to[:20], "target_support_order": to[20:]}
            else:
                pools = self.frozen[f"{self.which}:{cls}"]
            ss = self.rng.choice(pools["source_support_pool"], 16, replace=False).tolist()
            ts = pools["target_support_order"][:k]
            aug = self.which == "train"
            return OfficeBatch(
                self._fetch(ss, aug), self._fetch(pools["source_query"], aug),
                self._fetch(ts, aug), self._fetch(pools["target_query"], aug),
                torch.tensor(0, device=self.device, dtype=torch.long),
                {"condition": cls, "k": len(ts), "k_requested": k, "split": self.which,
                 "source_support_ids": ss, "source_query_ids": list(pools["source_query"]),
                 "target_support_ids": list(ts), "target_query_ids": list(pools["target_query"])})

    return RelationOfficeLoader


def bind(cls, rel: str, pools: dict | None, train_classes: list | None = None):
    cls.src_dom, cls.tgt_dom = RELATIONS[rel]
    cls.frozen = pools
    if PROTOCOL[rel] is not FROZEN:
        cls.k_eval = PROTOCOL[rel]["k_eval"]
        cls.train_classes = train_classes
        assert train_classes, "the reduced protocol needs its frozen training-class list"
    return cls


def cmd_pools(a) -> None:
    import csv
    out = HERE / "work" / f"office_{a.relation}_pools.json"
    if out.exists():
        raise FileExistsError(f"pools already frozen: {out}")
    src_dom, tgt_dom = RELATIONS[a.relation]
    proto = PROTOCOL[a.relation]
    tq, ms = proto["tgt_query"], proto["min_support"]
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = list(csv.DictReader((MANIFEST.parent / "officehome_images.csv").open(encoding="utf-8")))
    rng = np.random.default_rng(20261107)
    pools, short_train, train_classes = {}, {}, []
    if a.relation == "P2C":
        # the paper's own held-out pools, renamed field by field; nothing is redrawn
        for key, p in man["pools"].items():
            pools[key] = {"source_query": p["product_query"],
                          "source_support_pool": p["product_support_pool"],
                          "target_query": p["clipart_query"],
                          "target_support_order": p["clipart_support_order"]}
            assert len(pools[key]["source_support_pool"]) >= 16
            assert len(pools[key]["target_support_order"]) >= 10
        out.write_text(json.dumps({"relation": "P2C", "source": src_dom, "target": tgt_dom,
                                   "seed": f"manifest pools (pool_seed {man['pool_seed']})",
                                   "manifest_sha256": sha(MANIFEST),
                                   "train_classes_short_of_protocol": {},
                                   "pools": pools}, indent=1), encoding="utf-8")
        print(f"P2C: copied {len(pools)} frozen held-out pools from the manifest")
        return
    for which in ("train", "val", "test"):
        for cls in man["split"][which]:
            src = sorted(r["id"] for r in rows if r["class"] == cls and r["domain"] == src_dom)
            tgt = sorted(r["id"] for r in rows if r["class"] == cls and r["domain"] == tgt_dom)
            if which == "train":
                # training episodes keep the frozen shape: 16 + 16 source, 20 + 10 target
                if len(tgt) - 20 < 10 or len(src) - 16 < 16:
                    short_train[cls] = dict(source=len(src), target=len(tgt))
                if proto["train_min_target"] is None or (
                        len(tgt) >= proto["train_min_target"] and len(src) >= 32):
                    train_classes.append(cls)
                continue
            so, to = rng.permutation(src).tolist(), rng.permutation(tgt).tolist()
            p = {"source_query": so[:16], "source_support_pool": so[16:],
                 "target_query": to[:tq], "target_support_order": to[tq:]}
            assert len(p["source_support_pool"]) >= 16 and len(p["target_support_order"]) >= ms, cls
            assert not set(p["source_query"]) & set(p["source_support_pool"])
            assert not set(p["target_query"]) & set(p["target_support_order"])
            pools[f"{which}:{cls}"] = p
    extra = {}
    if proto is not FROZEN:
        assert not set(short_train) & set(train_classes)
        extra = {"protocol": {k: list(v) if isinstance(v, tuple) else v for k, v in proto.items()},
                 "train_classes": train_classes,
                 "deviation": ("reduced protocol (N7): training restricted to classes with at least "
                               f"{proto['train_min_target']} target images; held-out pools have "
                               f"{tq} target queries; K_T <= {max(proto['k_eval'])}")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"relation": a.relation, "source": src_dom, "target": tgt_dom,
                               "seed": 20261107, "manifest_sha256": sha(MANIFEST),
                               "train_classes_short_of_protocol": short_train, **extra,
                               "pools": pools}, indent=1), encoding="utf-8")
    print(f"froze {len(pools)} held-out pools; train classes short of K=10 support: "
          f"{len(short_train)} {sorted(short_train)}; training classes kept: {len(train_classes)}")


def load_domain_features(src_dom: str, tgt_dom: str):
    """DINOv2-small features of real images for the two domains of a relation.

    The original cache holds Product and Clipart only. A missing domain is extracted with
    the very functions that built that cache (run_preflight_audits.office_images and
    dino_features: full-resolution images through the DINOv2 processor), into a separate
    cache in this experiment's work directory; the original cache is never modified.
    """
    cache = np.load(ROOT / "cache" / "office_dinov2_small.npz")
    X, dom, lab = cache["features"], cache["domains"], cache["labels"]
    missing = [d for d in (src_dom, tgt_dom) if d not in set(dom.tolist())]
    for m in missing:
        # Real World lives in the first extra cache (built for P2R); later domains get their
        # own file, so no existing cache is ever rewritten.
        first = HERE / "work" / "office_dinov2_small_extra.npz"
        if first.exists() and m in set(np.load(first)["domains"].tolist()):
            extra_path = first
        else:
            extra_path = HERE / "work" / f"office_dinov2_small_extra_{m.replace(' ', '_')}.npz"
        if not extra_path.exists():
            assert extra_path != first
            import torch
            from transformers import AutoImageProcessor, AutoModel
            sys.path.insert(0, str(ROOT / "scripts"))
            import run_preflight_audits as rpa
            images, domains, labels, _ = rpa.office_images()
            keep = domains == m
            model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True)
            model = model.to(rpa.DEVICE).eval()
            proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
            with torch.inference_mode():
                feats = rpa.dino_features([im for im, k in zip(images, keep) if k], model, proc)
            np.savez_compressed(extra_path, features=feats, domains=domains[keep], labels=labels[keep])
            del model
        ex = np.load(extra_path)
        sel = ex["domains"] == m
        assert sel.any(), f"extra cache lacks {m}"
        X = np.concatenate([X, ex["features"][sel]])
        dom = np.concatenate([dom, ex["domains"][sel]])
        lab = np.concatenate([lab, ex["labels"][sel]])
    return X, dom, lab


def load_pools(rel: str) -> dict:
    d = json.loads((HERE / "work" / f"office_{rel}_pools.json").read_text(encoding="utf-8"))
    assert d["manifest_sha256"] == sha(MANIFEST)
    return d["pools"]


def load_train_classes(rel: str) -> list | None:
    """The frozen training-class list of a reduced-protocol relation; None for the frozen one."""
    if PROTOCOL[rel] is FROZEN:
        return None
    d = json.loads((HERE / "work" / f"office_{rel}_pools.json").read_text(encoding="utf-8"))
    assert d["manifest_sha256"] == sha(MANIFEST)
    return d["train_classes"]


def bound_loader(rel: str):
    return bind(make_loader_class(), rel, load_pools(rel), load_train_classes(rel))


def cmd_train(a) -> None:
    import episodes.officehome as eo
    from baselines.film_conditioning import FiLMScoreModel
    from config.base_config import BaseConfig
    from training.loop import train

    eo.OfficeHomeLoader = bound_loader(a.relation)
    cfg = BaseConfig()
    cfg.episodes.scheme = "officehome"
    cfg.episodes.officehome_path = str(MANIFEST)
    cfg.episodes.enc_source_images = 16
    cfg.episodes.query_batch = 20
    cfg.episodes.k_shots = (10,)
    cfg.model.k = 16
    cfg.model.backbone = "film_unet"
    cfg.model.score_model = "film"
    size = 32 if a.smoke else 64
    cfg.model.backbone_kwargs = dict(base_channels=64, channel_mult=(1, 2, 2), num_res_blocks=2,
                                     attn_resolutions=(16,), image_size=size, image_channels=3,
                                     k=16, film_mode="per_block")
    cfg.model.transport_kind = "linear"
    cfg.train.steps = a.steps or 50000
    cfg.train.ckpt_every = 5000 if not a.steps else 10**9
    cfg.train.diagnose_every = 5000 if not a.steps else 10**9
    cfg.train.log_every = 50
    cfg.train.lr = 2e-4
    cfg.train.ema_decay = .999
    cfg.train.grad_accum_steps = 2
    cfg.global_seed = 12345
    if a.device:
        cfg.device = a.device
    arm = getattr(a, "arm", "meta")
    verify = getattr(a, "verify", False)
    if arm == "meta" and a.relation == "P2C":
        raise SystemExit("P2C's meta model is the submitted paper's checkpoint; it is not retrained")
    if arm == "direct":
        import training.loop as tl
        tl.meta_step = make_direct_step()
    if verify:
        cfg.train.steps = 1
    cfg.run_name = (f"office_{a.relation}" + ("_direct" if arm == "direct" else "")
                    + "_film_linear_seed12345_eff64" + ("_smoke" if a.steps else "")
                    + ("_verify" if verify else ""))
    ckdir = (HERE / "work" / ("verify" if verify else "checkpoints")).resolve()
    ckdir.mkdir(parents=True, exist_ok=True)
    cfg.train.ckpt_dir = str(ckdir)
    if verify:
        for f in ckdir.glob(f"{cfg.run_name}_*"):
            f.unlink()
    if any(ckdir.glob(f"{cfg.run_name}_step*.pt")):
        raise FileExistsError(f"refusing to overwrite {cfg.run_name}")
    if verify:
        compare_config(a.relation, cfg)
    tc = load_train_classes(a.relation)
    print(f"E4 {a.relation} [{arm}]: {RELATIONS[a.relation][0]} -> {RELATIONS[a.relation][1]}"
          + (f"; reduced protocol, {len(tc)} training classes" if tc else ""), flush=True)
    train(cfg, model_cls=FiLMScoreModel)
    if verify:
        check_step1(ckdir / f"{cfg.run_name}_log.jsonl", meta_log(a.relation), exact=False)


def make_direct_step():
    """training.meta_train.meta_step with the CIFAR direct arm's loss (train_arm.py):
    lam_tr L_tr + lam_z |z_S|^2, the generator conditioned on A r(D_S) + b only.

    The body is meta_step's, line for line. Every branch is still evaluated, so the random
    streams, the episodes and the initial weights match the meta run; only the gradient
    differs (plan G2).
    """
    import torch
    from diffusion.forward import q_sample
    from diffusion.losses import denoising_loss
    from training.meta_train import MetaOutputs, compute_coordinates

    def direct_step(model, encoder, transport, batch, cfg):
        sched = model.schedule
        w, gamma = cfg.diffusion.loss_weighting, cfg.diffusion.min_snr_gamma
        z_s, z_enc_t, z_tld_t = compute_coordinates(encoder, transport, batch)
        if model.training:
            model.update_center(z_s, z_enc_t)
        nb_s = q_sample(sched, batch.src_query)
        n_s = batch.src_query.shape[0]
        eps_s = model.eps_hat(nb_s.x_t, nb_s.t, z_s.unsqueeze(0).expand(n_s, -1))
        l_src = denoising_loss(nb_s.eps, eps_s, nb_s.t, sched, w, gamma)
        nb_t = q_sample(sched, batch.tgt_query)
        n_t = batch.tgt_query.shape[0]
        eps_tgt, eps_trans = model.eps_hat_many(
            nb_t.x_t, nb_t.t,
            [z_enc_t.unsqueeze(0).expand(n_t, -1), z_tld_t.unsqueeze(0).expand(n_t, -1)])
        l_tgt = denoising_loss(nb_t.eps, eps_tgt, nb_t.t, sched, w, gamma)
        l_trans = denoising_loss(nb_t.eps, eps_trans, nb_t.t, sched, w, gamma)
        l_z = z_s.pow(2).sum()
        t = cfg.train
        loss = t.lambda_trans * l_trans + t.lambda_z * l_z
        with torch.no_grad():
            metrics = {
                "L_meta": loss.item(), "L_src": l_src.item(), "L_tgt": l_tgt.item(),
                "L_trans": l_trans.item(), "L_z": l_z.item(),
                "trans_gain": (l_tgt - l_trans).item(), "|z_S|": z_s.norm().item(),
                "z_center_norm": model.z_center.norm().item(),
                "|z_enc_T|": z_enc_t.norm().item(),
                "|dz_transport|": (z_tld_t - z_s).norm().item(),
                "|z_tld-z_enc|": (z_tld_t - z_enc_t).norm().item(),
                "M_S": float(batch.src_support.shape[0]), "K_T": float(batch.tgt_support.shape[0]),
                "n_src_query": float(batch.src_query.shape[0]),
                "n_tgt_query": float(batch.tgt_query.shape[0])}
        return MetaOutputs(loss=loss, z_s=z_s, z_enc_t=z_enc_t, z_tld_t=z_tld_t, metrics=metrics)

    return direct_step


STEP1_KEYS = ("L_src", "L_tgt", "L_trans", "|z_S|", "|z_enc_T|", "|z_tld-z_enc|", "M_S", "K_T")


def check_step1(log: Path, ref_log: Path, exact: bool) -> dict:
    """The direct arm's step-1 forward quantities must equal the meta run's.

    exact (same device type as the meta run, i.e. the real GPU run): every key, including the
    losses, must match bit for bit: same weights, same episode, same noise draws.
    not exact (CPU verify against a GPU log): CPU and CUDA draw different diffusion noise, so
    the losses cannot match; the coordinates must (same weights, same episode images), to
    float precision across devices.
    """
    first = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    ref = json.loads(ref_log.read_text(encoding="utf-8").splitlines()[0])
    assert first.get("step", 1) == 1 and ref.get("step", 1) == 1
    keys = STEP1_KEYS if exact else ("|z_S|", "|z_enc_T|", "M_S", "K_T")
    gaps = {k: abs(first[k] - ref[k]) / max(abs(ref[k]), 1e-12) for k in keys}
    if not exact:   # a difference of two near-equal vectors: compare it in absolute terms
        gaps["|z_tld-z_enc| (absolute)"] = abs(first["|z_tld-z_enc|"] - ref["|z_tld-z_enc|"])
    # GPU runs use bfloat16 autocast (about 3 significant digits); a different episode moves
    # the coordinate norms by 10-30 %, so 1e-2 separates precision from a real mismatch
    tol = 0.0 if exact else 1e-2
    print("step-1 gaps against the meta run:", json.dumps(gaps), flush=True)
    bad = {k: v for k, v in gaps.items() if v > tol}
    assert not bad, f"step 1 differs from the meta run: {bad}"
    return gaps


def compare_config(rel: str, cfg) -> None:
    """Every training-relevant config field must equal the meta run's stored config."""
    import dataclasses
    import torch
    cks = sorted((HERE / "work" / "checkpoints").glob(f"office_{rel}_film_linear_seed12345_eff64_step*.pt"))
    ref_path = PAPER_P2C if rel == "P2C" else (cks[-1] if cks else None)
    if ref_path is None:
        print(f"no {rel} meta checkpoint yet; config comparison skipped", flush=True)
        return
    stored = torch.load(ref_path, map_location="cpu", weights_only=False, mmap=True)["config"]
    mine = dataclasses.asdict(cfg)
    skip = {"ckpt_dir", "run_name", "device", "officehome_path", "steps", "ckpt_every",
            "diagnose_every", "log_every"}
    diffs = []
    for sec in ("model", "train", "diffusion", "episodes", "adapt"):
        for k, v in stored.get(sec, {}).items():
            if k in skip or k not in mine.get(sec, {}):
                continue
            norm = lambda x: json.loads(json.dumps(x, default=str))   # tuples -> lists
            if norm(mine[sec][k]) != norm(v):
                diffs.append((sec, k, v, mine[sec][k]))
    for k in ("global_seed",):
        if stored.get(k) != mine.get(k):
            diffs.append(("", k, stored.get(k), mine.get(k)))
    assert not diffs, f"config differs from the meta run {ref_path.name}: {diffs}"
    print(f"config matches {ref_path.name}", flush=True)


def cmd_evaluate(a) -> None:
    import torch
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_office as eo_eval                 # reuse its feature and sampling helpers
    from adaptation.budget import AdaptBudget
    from adaptation.coordinate import adapt
    from episodes.officehome import load_officehome_split
    from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein
    from posthoc_controls import load_checkpoint

    d = torch.device(a.device)
    src_dom, tgt_dom = RELATIONS[a.relation]
    ck = ckpt_path(a.relation, a.ckpt)
    model, enc, tr, cfg, step, ema = load_checkpoint(str(ck), d)
    sp = load_officehome_split(str(MANIFEST))
    Loader = bound_loader(a.relation)
    loader = Loader(sp, "test", d, cfg.model.backbone_kwargs.get("image_size", 64), 4321)
    k_eval = PROTOCOL[a.relation]["k_eval"]
    t_budget = json.loads((PC_METRICS / "target_only_tuning.json").read_text())["chosen"]
    f_budget = json.loads((PC_METRICS / "full_ft_tuning.json").read_text())["chosen"]
    dm = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(d).eval()
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
    cm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(d).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    names = sp["class_names"]
    display = [x.replace("_", " ") for x in names]
    display[names.index("Postit_Notes")] = "Post-it Notes"
    prompts = [f"{q} {c}" for c in display for q in ("a picture of a", "an image of a", "a photo of a")]
    with torch.inference_mode():
        tf = cm.get_text_features(**{k: v.to(d) for k, v in cp(text=prompts, return_tensors="pt",
                                                                padding=True).items()})
        tf = tf.pooler_output if hasattr(tf, "pooler_output") else tf
        tf = eo_eval.norm(eo_eval.norm(tf).reshape(65, 3, -1).mean(1))
    X, dom, lab = load_domain_features(src_dom, tgt_dom)
    splitof = {c: s for s, cs in sp["split"].items() for c in cs}
    ss = np.array([splitof[names[int(y)]] for y in lab])
    two = np.isin(dom, [src_dom, tgt_dom])
    yd = (dom == tgt_dom).astype(int)
    domclf = LogisticRegression(C=10, max_iter=2000, class_weight="balanced", solver="lbfgs",
                                random_state=12345).fit(X[(ss == "train") & two], yd[(ss == "train") & two])
    assert set(yd[(ss == "train") & two].tolist()) == {0, 1}, "domain classifier needs both domains"
    held = (ss == "test") & two
    calib = {"domain_classifier_heldout_accuracy": float((domclf.predict(X[held]) == yd[held]).mean()),
             "domain_feature_counts": {d: int((dom == d).sum()) for d in (src_dom, tgt_dom)}}

    def gen(m, z, seed, n):
        size = cfg.model.backbone_kwargs.get("image_size", 64)
        return eo_eval.ddim_sample(m.schedule, eo_eval.make_eps_fn(m, z), (n, 3, size, size), d, 50, 0,
                                   torch.Generator(device=d).manual_seed(seed))

    def score(x, rf, target_label):
        ff = eo_eval.dfeat(x, dm, dp, d)
        cf = eo_eval.cfeat(x, cm, cp, d)
        g = torch.Generator().manual_seed(4321)
        return dict(sw=float(sliced_wasserstein(ff.cpu(), rf, 256, generator=g)),
                    mmd=float(energy_mmd(ff.cpu(), rf)),
                    identity=float(((cf @ tf.T).argmax(1) == target_label).float().mean()),
                    target_share=float(domclf.predict(ff.cpu().numpy()).mean()))

    classes = sp["split"]["test"][: a.classes or None]
    rows = []
    for ci, cls in enumerate(classes):
        label = names.index(cls)
        for rep in range(a.repeats):
            base = loader.sample(1, cls)
            rf = eo_eval.dfeat(base.tgt_query, dm, dp, d).cpu()
            real_id = float(((eo_eval.cfeat(base.tgt_query, cm, cp, d) @ tf.T).argmax(1) == label)
                            .float().mean())
            with torch.no_grad():
                zs = enc(base.src_support)
                arms = {"correct_transport": tr(zs.unsqueeze(0), None).squeeze(0),
                        "relation_only": tr(torch.zeros_like(zs).unsqueeze(0), None).squeeze(0),
                        "source_reuse": zs}
                for wc in sp["wrong_source_assignments"][cls]:
                    wb = loader.sample(1, wc)
                    arms[f"wrong_transport:{wc}"] = tr(enc(wb.src_support).unsqueeze(0), None).squeeze(0)
            seed = 4321 + 1000 * ci + rep
            for arm, z in arms.items():
                x = gen(model, z, seed, a.n_samples)
                rows.append({"class": cls, "repeat": rep, "K_T": 0, "arm": arm, "seed": seed,
                             "real_identity": real_id, **score(x, rf, label)})
            for k in k_eval:
                b = loader.sample(k, cls)
                assert b.tgt_support.shape[0] == k, (cls, k, b.tgt_support.shape[0])
                for arm in ("target_only", "full_ft"):
                    if arm == "target_only":
                        c = t_budget[str(k)]
                        bud = AdaptBudget(steps=int(c["steps"]), lr=float(c["lr"]),
                                          beta0=float(c["beta0"]), noise_batch=cfg.adapt.noise_batch)
                    else:
                        c = f_budget[str(k)]
                        bud = AdaptBudget(steps=int(c["steps"]), lr_weights=float(c["lr_weights"]),
                                          noise_batch=32)
                    t0 = time.perf_counter()
                    st = adapt(arm, model, enc, tr, b, bud, cfg.diffusion.loss_weighting,
                               generator=torch.Generator(device=d).manual_seed(seed + 1))
                    x = gen(st.model or model, st.z, seed, a.n_samples)
                    rows.append({"class": cls, "repeat": rep, "K_T": k, "arm": arm, "seed": seed,
                                 "target_steps": st.steps_taken, "seconds": time.perf_counter() - t0,
                                 "real_identity": real_id, **score(x, rf, label)})
                    del st
                    if d.type == "cuda":
                        torch.cuda.empty_cache()
        print(f"{a.relation}: class {ci + 1}/{len(classes)} {cls}", flush=True)

    metrics = ("sw", "mmd", "identity", "target_share")
    task = {}
    for r in rows:
        grp = "wrong_transport" if r["arm"].startswith("wrong_transport:") else r["arm"]
        task.setdefault((r["class"], r["K_T"], grp), []).append(r)
    task = {key: {m: float(np.mean([x[m] for x in v])) for m in metrics + ("real_identity",)}
            for key, v in task.items()}
    rng = np.random.default_rng(4321)
    idx = rng.integers(0, len(classes), (10000, len(classes)))
    comps = {}
    for k, comp in ([(0, "wrong_transport"), (0, "relation_only"), (0, "source_reuse")]
                    + [(k, arm) for k in k_eval for arm in ("target_only", "full_ft")]):
        comps[f"K{k}:{comp}"] = {}
        for m in metrics:
            # correct transport reads no target image, so its K_T = 0 samples serve every K_T
            vals = np.array([(task[(c, k, comp)][m] - task[(c, 0, "correct_transport")][m])
                             * (1 if m in ("sw", "mmd") else -1) for c in classes])
            b = vals[idx].mean(1)
            comps[f"K{k}:{comp}"][m] = dict(mean=float(vals.mean()), lo=float(np.percentile(b, 2.5)),
                                            hi=float(np.percentile(b, 97.5)))
    means = {f"K{k}:{arm}|{m}": float(np.mean([v[m] for (c, kk, aa), v in task.items()
                                               if kk == k and aa == arm]))
             for (c, k, arm) in task for m in metrics + ("real_identity",)}
    out = HERE / "work" / f"office_{a.relation}_test{a.tag}.json"
    out.write_text(json.dumps({"relation": a.relation, "source": src_dom, "target": tgt_dom,
                               "checkpoint": str(ck), "step": step, "ema": ema,
                               "baseline_budgets": "Product->Clipart validation-selected, transferred",
                               "protocol": {k: list(v) if isinstance(v, tuple) else v
                                            for k, v in PROTOCOL[a.relation].items()},
                               "calibration": calib, "means": means,
                               "comparisons_positive_favours_correct_transport": comps,
                               "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps({"calibration": calib, "K0": {k: v for k, v in comps.items() if k.startswith("K0")}},
                     indent=1))


def cmd_direct(a) -> None:
    """G1 semantic-capacity gate (STATUS.md, N4): decode the directly estimated target
    coordinate z_T = r(abundant target support) and score it with the E4 instruments.

    Mirrors the direct-target stage of
    meta_diffusion_officehome_crc/scripts/run_office_priority_diagnostics.py (the
    Product->Clipart version in the submitted appendix): the coordinate is encoded from
    every target-domain image of the class except its 20 queries, 96 DDIM-50 samples are
    drawn, and identity is scored against the same class's real queries. Diagnostic only:
    it reads target images no deployment route may read.

    Held-out classes use the frozen pools (target_support_order) and the noise seed of E4
    repeat 0 (4321 + 1000 * class index), so each row pairs with that class's E4
    correct-transport generations. Training classes, whose images the model saw in
    training, get a fresh 20-query split (seed 20261111) and measure rendering capacity
    on seen classes.
    """
    import torch
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_office as eo_eval
    from episodes.officehome import load_officehome_split
    from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein
    from posthoc_controls import load_checkpoint

    d = torch.device(a.device)
    src_dom, tgt_dom = RELATIONS[a.relation]
    ck = ckpt_path(a.relation, a.ckpt)
    model, enc, tr, cfg, step, ema = load_checkpoint(str(ck), d)
    assert step == 50000 and ema, f"expected the 50k EMA checkpoint, got step {step}"
    sp = load_officehome_split(str(MANIFEST))
    pools = load_pools(a.relation)
    proto = PROTOCOL[a.relation]
    train_kept = load_train_classes(a.relation)
    Loader = bound_loader(a.relation)
    loader = Loader(sp, "test", d, cfg.model.backbone_kwargs.get("image_size", 64), 4321)
    dm =AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(d).eval()
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
    cm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(d).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    names = sp["class_names"]
    display = [x.replace("_", " ") for x in names]
    display[names.index("Postit_Notes")] = "Post-it Notes"
    prompts = [f"{q} {c}" for c in display for q in ("a picture of a", "an image of a", "a photo of a")]
    with torch.inference_mode():
        tf = cm.get_text_features(**{k: v.to(d) for k, v in cp(text=prompts, return_tensors="pt",
                                                                padding=True).items()})
        tf = tf.pooler_output if hasattr(tf, "pooler_output") else tf
        tf = eo_eval.norm(eo_eval.norm(tf).reshape(65, 3, -1).mean(1))
    X, dom, lab = load_domain_features(src_dom, tgt_dom)
    splitof = {c: s for s, cs in sp["split"].items() for c in cs}
    ss = np.array([splitof[names[int(y)]] for y in lab])
    two = np.isin(dom, [src_dom, tgt_dom])
    yd = (dom == tgt_dom).astype(int)
    domclf = LogisticRegression(C=10, max_iter=2000, class_weight="balanced", solver="lbfgs",
                                random_state=12345).fit(X[(ss == "train") & two], yd[(ss == "train") & two])

    def gen(z, seed, n):
        size = cfg.model.backbone_kwargs.get("image_size", 64)
        return eo_eval.ddim_sample(model.schedule, eo_eval.make_eps_fn(model, z), (n, 3, size, size),
                                   d, 50, 0, torch.Generator(device=d).manual_seed(seed))

    def score(x, rf, label):
        ff = eo_eval.dfeat(x, dm, dp, d)
        cf = eo_eval.cfeat(x, cm, cp, d)
        g = torch.Generator().manual_seed(4321)
        return dict(sw=float(sliced_wasserstein(ff.cpu(), rf, 256, generator=g)),
                    mmd=float(energy_mmd(ff.cpu(), rf)),
                    identity=float(((cf @ tf.T).argmax(1) == label).float().mean()),
                    target_share=float(domclf.predict(ff.cpu().numpy()).mean()))

    e4 = json.loads((HERE / "work" / f"office_{a.relation}_test.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261111)
    rows = []
    for which in ("test", "train"):
        classes = sp["split"][which]
        if which == "train" and train_kept is not None:
            classes = [c for c in classes if c in set(train_kept)]   # the classes it trained on
        classes = classes[: a.classes or None]
        for ci, cls in enumerate(classes):
            label = names.index(cls)
            if which == "test":
                p = pools[f"test:{cls}"]
                support, query, seed = p["target_support_order"], p["target_query"], 4321 + 1000 * ci
            else:
                tgt = sorted(r[0] for r in loader.records if r[1] == tgt_dom and r[2] == label)
                perm = rng.permutation(tgt).tolist()
                support, query, seed = perm[20:], perm[:20], 900000 + ci
            # test pools guarantee >= 10 support images; a short training class (P2R: Marker)
            # is kept and flagged rather than dropped
            assert not set(support) & set(query), cls
            assert len(query) == (proto["tgt_query"] if which == "test" else 20), (cls, len(query))
            assert len(support) >= (proto["min_support"] if which == "test" else 1), (cls, len(support))
            with torch.no_grad():
                z = enc(loader._fetch(support, False))
                real = loader._fetch(query, False)
                rf = eo_eval.dfeat(real, dm, dp, d).cpu()
                real_id = float(((eo_eval.cfeat(real, cm, cp, d) @ tf.T).argmax(1) == label)
                                .float().mean())
                x = gen(z, seed, a.n_samples)
            row = {"split": which, "class": cls, "seed": seed, "target_support_n": len(support),
                   "query_n": len(query), "real_identity": real_id, **score(x, rf, label)}
            if which == "test":
                same = [r for r in e4["rows"] if r["class"] == cls and r["arm"] == "correct_transport"]
                assert len(same) == 8 and same[0]["seed"] == seed, (cls, len(same))
                row["transport_mean_over_repeats"] = {m: float(np.mean([r[m] for r in same]))
                                                      for m in ("sw", "mmd", "identity", "target_share")}
                row["transport_repeat0_same_noise"] = {m: same[0][m] for m in
                                                       ("sw", "mmd", "identity", "target_share")}
            rows.append(row)
            print(f"{a.relation} direct {which} {ci + 1}/{len(classes)} {cls}: "
                  f"identity {row['identity']:.3f} (real {real_id:.3f})", flush=True)

    boot = np.random.default_rng(20261020)
    summary = {}
    for which in ("test", "train"):
        rs = [r for r in rows if r["split"] == which]
        idx = boot.integers(0, len(rs), (10000, len(rs)))
        s = {}
        for m in ("identity", "real_identity", "sw", "mmd", "target_share"):
            v = np.array([r[m] for r in rs])
            b = v[idx].mean(1)
            s[m] = dict(mean=float(v.mean()), lo=float(np.percentile(b, 2.5)),
                        hi=float(np.percentile(b, 97.5)))
        if which == "test":
            for m in ("identity", "sw", "mmd", "target_share"):
                v = np.array([r[m] - r["transport_mean_over_repeats"][m] for r in rs])
                b = v[idx].mean(1)
                s[f"direct_minus_transport|{m}"] = dict(
                    mean=float(v.mean()), lo=float(np.percentile(b, 2.5)),
                    hi=float(np.percentile(b, 97.5)))
        s["n_classes"] = len(rs)
        s["chance_identity"] = 1 / 65
        summary[which] = s
    out = HERE / "work" / f"office_{a.relation}_direct{a.tag}.json"
    out.write_text(json.dumps({"relation": a.relation, "source": src_dom, "target": tgt_dom,
                               "checkpoint": str(ck), "step": step, "ema": ema,
                               "note": "diagnostic only: reads abundant target support",
                               "summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


TRANSFER = ("nn", "ridge", "kernel")
MS_SWEEP = (1, 4)                      # M_S = 16 is the E4 rows' own correct transport


def fit_transfer(enc, tr, loader, classes, src_dom, tgt_dom, names, d):
    """N1's predictors for one Office-Home relation, fitted on training classes only.

    Per training class: ct.DRAWS coordinates of 16 source images (the deployment M_S), the
    full-source-pool prototype, and z_T = r(all target-domain images of the class). Estimators
    and leave-one-class-out selection are coord_transfer.py's own. Also returns the relation's
    heterogeneity: how well one relation explains class-specific targets, in units of the
    spread of the class targets.
    """
    import torch
    import coord_transfer as ct
    rng = np.random.default_rng(20261112)
    xs, yt, cls, proto, targ = [], [], [], [], []
    with torch.no_grad():
        for j, c in enumerate(classes):
            label = names.index(c)
            src = sorted(r[0] for r in loader.records if r[1] == src_dom and r[2] == label)
            tgt = sorted(r[0] for r in loader.records if r[1] == tgt_dom and r[2] == label)
            zt = enc(loader._fetch(tgt, False)).cpu().numpy().astype(np.float64)
            draws = np.stack([enc(loader._fetch(rng.choice(src, 16, replace=False).tolist(), False))
                              .cpu().numpy() for _ in range(ct.DRAWS)]).astype(np.float64)
            xs.append(draws)
            yt.append(np.repeat(zt[None], ct.DRAWS, 0))
            cls += [j] * ct.DRAWS
            proto.append(enc(loader._fetch(src, False)).cpu().numpy().astype(np.float64))
            targ.append(zt)
        xs, yt, cls = np.concatenate(xs), np.concatenate(yt), np.array(cls)
        proto, targ = np.stack(proto), np.stack(targ)
        z_tr = tr(torch.tensor(xs, dtype=torch.float32, device=d), None).cpu().numpy()
    chosen, table = ct.loco_select(xs, yt, cls, proto, targ)
    fits = {"nn": (proto, targ, chosen["nn"]["k"]),
            "ridge": ct._ridge_fit(xs, yt, chosen["ridge"]["lam"]),
            "kernel": ct._kernel_fit(xs, yt, chosen["kernel"]["lam"], chosen["kernel"]["width"])}

    def predict(method, z):
        x = np.atleast_2d(np.asarray(z, dtype=np.float64))
        if method == "nn":
            p, t, k = fits["nn"]
            return ct._nn_predict(p, t, x, k)
        if method == "ridge":
            return ct._ridge_predict(fits["ridge"], x)
        return ct._kernel_predict(fits["kernel"], x)

    # Heterogeneity in the benchmark experiments's units (bench coord step), so that Office-Home,
    # DomainNet, NICO++ and E6 share one axis: spread = mean over pairs of training classes of
    # |z_T,i - z_T,j|^2; r_i = z_T,i - transport(z_S,i) with z_S the class prototype.
    n = len(targ)
    d2 = ((targ[:, None, :] - targ[None, :, :]) ** 2).sum(-1)
    spread = float(d2[np.triu_indices(n, 1)].mean())
    with torch.no_grad():
        z_tr_proto = tr(torch.tensor(proto, dtype=torch.float32, device=d), None).cpu().numpy()
    r = targ - z_tr_proto
    rn = np.sqrt((r ** 2).sum(1)) / np.sqrt(spread)
    draw_rn = np.sqrt(((z_tr - yt) ** 2).sum(1)).reshape(n, -1).mean(1) / np.sqrt(spread)
    hetero = {"n_train_classes": n, "spread_pairwise": spread,
              "r_over_sqrt_spread_prototype": {"mean": float(rn.mean()), "sd": float(rn.std(ddof=1))},
              "r_over_sqrt_spread_MS16": {"mean": float(draw_rn.mean()), "sd": float(draw_rn.std(ddof=1))},
              "r2_over_spread_prototype": {"mean": float((rn ** 2).mean()), "sd": float((rn ** 2).std(ddof=1))},
              "mean_r_over_sqrt_spread": float(np.sqrt((r.mean(0) ** 2).sum()) / np.sqrt(spread)),
              "dispersion_r_over_spread": float(((r - r.mean(0)) ** 2).sum(1).mean() / spread),
              "source_reuse_r2_over_spread_MS16": float(((xs - yt) ** 2).sum(1).mean() / spread),
              "loco_r2_over_spread": {m: float(chosen[m]["loco_err"] / spread) for m in TRANSFER},
              "note": "units as in the benchmark experiments's coord step: spread = mean pairwise "
                      "squared distance between training-class targets; loco = leave-one-class-out"}
    return predict, chosen, hetero


def cmd_routes(a) -> None:
    """New K_T = 0 routes for one relation, paired episode by episode with its E4 rows.

    Replays cmd_evaluate's sampling stream exactly (the same loader seed and the same
    sequence of draws), so every new route sees the source support and the noise seed of
    the stored E4 row it is compared with. Re-generating the stored correct transport at
    repeat 0 of every class checks this pairing.

    Routes:
      direct_transport     the direct-conditioning arm (make_direct_step), A r(D_S) + b
      {nn,ridge,kernel}_transfer   N1 predictors fitted on training classes (fit_transfer)
      transport_ms{1,4}, source_reuse_ms{1,4}   E5 source-budget sweep on nested subsets
    """
    import torch
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_office as eo_eval
    from episodes.officehome import load_officehome_split
    from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein
    from posthoc_controls import load_checkpoint

    d = torch.device(a.device)
    rel_name = a.relation
    src_dom, tgt_dom = RELATIONS[rel_name]
    k_eval = PROTOCOL[rel_name]["k_eval"]
    ck_m, ck_d = ckpt_path(rel_name, a.meta_ckpt), ckpt_path(rel_name, a.direct_ckpt)
    model, enc, tr, cfg, step, ema = load_checkpoint(str(ck_m), d)
    run_d = torch.load(ck_d, map_location="cpu", weights_only=False, mmap=True)["config"]["run_name"]
    assert "_direct_" in run_d, f"{ck_d.name} is not a direct-conditioning run ({run_d})"
    model_d, enc_d, tr_d, cfg_d, step_d, ema_d = load_checkpoint(str(ck_d), d)
    test_json = Path(a.test_json) if a.test_json else HERE / "work" / f"office_{rel_name}_test.json"
    e4 = json.loads(test_json.read_text(encoding="utf-8"))
    assert Path(e4["checkpoint"]).resolve() == ck_m.resolve(), "E4 rows come from another model"
    stored = {(r["class"], r["repeat"], r["arm"]): r for r in e4["rows"] if r["K_T"] == 0}

    sp = load_officehome_split(str(MANIFEST))
    names = sp["class_names"]
    loader = bound_loader(rel_name)(sp, "test", d, cfg.model.backbone_kwargs.get("image_size", 64), 4321)
    dm = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(d).eval()
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
    cm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(d).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    display = [x.replace("_", " ") for x in names]
    display[names.index("Postit_Notes")] = "Post-it Notes"
    prompts = [f"{q} {c}" for c in display for q in ("a picture of a", "an image of a", "a photo of a")]
    with torch.inference_mode():
        tf = cm.get_text_features(**{k: v.to(d) for k, v in cp(text=prompts, return_tensors="pt",
                                                                padding=True).items()})
        tf = tf.pooler_output if hasattr(tf, "pooler_output") else tf
        tf = eo_eval.norm(eo_eval.norm(tf).reshape(65, 3, -1).mean(1))
    X, dom, lab = load_domain_features(src_dom, tgt_dom)
    splitof = {c: s for s, cs in sp["split"].items() for c in cs}
    ss = np.array([splitof[names[int(y)]] for y in lab])
    two = np.isin(dom, [src_dom, tgt_dom])
    yd = (dom == tgt_dom).astype(int)
    domclf = LogisticRegression(C=10, max_iter=2000, class_weight="balanced", solver="lbfgs",
                                random_state=12345).fit(X[(ss == "train") & two], yd[(ss == "train") & two])

    def gen(m, z, seed, n):
        size = cfg.model.backbone_kwargs.get("image_size", 64)
        return eo_eval.ddim_sample(m.schedule, eo_eval.make_eps_fn(m, z), (n, 3, size, size), d, 50, 0,
                                   torch.Generator(device=d).manual_seed(seed))

    def score(x, rf, target_label):
        ff = eo_eval.dfeat(x, dm, dp, d)
        cf = eo_eval.cfeat(x, cm, cp, d)
        g = torch.Generator().manual_seed(4321)
        return dict(sw=float(sliced_wasserstein(ff.cpu(), rf, 256, generator=g)),
                    mmd=float(energy_mmd(ff.cpu(), rf)),
                    identity=float(((cf @ tf.T).argmax(1) == target_label).float().mean()),
                    target_share=float(domclf.predict(ff.cpu().numpy()).mean()))

    train_classes = load_train_classes(rel_name) or list(sp["split"]["train"])
    predict, chosen, hetero = fit_transfer(enc, tr, loader, train_classes, src_dom, tgt_dom, names, d)
    print(f"{rel_name}: predictors {json.dumps({m: chosen[m] for m in TRANSFER})}", flush=True)

    to_u8 = lambda x: ((x[:8].float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
    classes = sp["split"]["test"][: a.classes or None]
    rows, samples, check = [], {}, []
    for ci, cls in enumerate(classes):
        label = names.index(cls)
        for rep in range(a.repeats):
            base = loader.sample(1, cls)                    # the same draws, in the same order,
            for wc in sp["wrong_source_assignments"][cls]:  # as cmd_evaluate
                loader.sample(1, wc)
            for k in k_eval:
                loader.sample(k, cls)
            seed = 4321 + 1000 * ci + rep
            rf = eo_eval.dfeat(base.tgt_query, dm, dp, d).cpu()
            with torch.no_grad():
                zs = enc(base.src_support)
                zs_np = zs.cpu().numpy()
                routes = {}
                if rep == 0:
                    routes["check_correct_transport"] = (model, tr(zs.unsqueeze(0), None).squeeze(0))
                routes["direct_transport"] = (model_d, tr_d(enc_d(base.src_support).unsqueeze(0), None).squeeze(0))
                for m in TRANSFER:
                    routes[f"{m}_transfer"] = (model, torch.tensor(predict(m, zs_np)[0], dtype=torch.float32, device=d))
                for ms in MS_SWEEP:
                    zm = enc(base.src_support[:ms])
                    routes[f"transport_ms{ms}"] = (model, tr(zm.unsqueeze(0), None).squeeze(0))
                    routes[f"source_reuse_ms{ms}"] = (model, zm)
                for route, (m_used, z) in routes.items():
                    x = gen(m_used, z, seed, a.n_samples)
                    sc = score(x, rf, label)
                    if route == "check_correct_transport":
                        ref = stored[(cls, rep, "correct_transport")]
                        assert ref["seed"] == seed
                        check.append({"class": cls, "sw_gap": abs(sc["sw"] - ref["sw"]),
                                      "identity_gap": abs(sc["identity"] - ref["identity"])})
                    else:
                        rows.append({"class": cls, "repeat": rep, "K_T": 0, "arm": route,
                                     "seed": seed, **sc})
                    if rep == 0:
                        samples[f"{cls}|{route}"] = to_u8(x)
                if rep == 0:
                    samples[f"{cls}|real_target_query"] = to_u8(base.tgt_query)
                    samples[f"{cls}|source_support"] = to_u8(base.src_support)
            if d.type == "cuda":
                torch.cuda.empty_cache()
        print(f"{rel_name} routes: class {ci + 1}/{len(classes)} {cls}; pairing gap "
              f"{check[-1]['sw_gap']:.2e}", flush=True)
    max_gap = max(c["sw_gap"] for c in check)
    assert max_gap < 1e-4, f"new routes are not paired with the E4 rows (SW gap {max_gap})"

    metrics = ("sw", "mmd", "identity", "target_share")
    sign = lambda m: 1 if m in ("sw", "mmd") else -1
    per = {}
    for r in rows:
        per.setdefault((r["class"], r["arm"]), []).append(r)
    idx = np.random.default_rng(4321).integers(0, len(classes), (10000, len(classes)))

    def boot(vals):
        b = vals[idx].mean(1)
        return dict(mean=float(vals.mean()), lo=float(np.percentile(b, 2.5)),
                    hi=float(np.percentile(b, 97.5)))

    comps = {}
    for route in sorted({r["arm"] for r in rows}):
        comps[route] = {}
        for m in metrics:
            vals = np.array([np.mean([sign(m) * (r[m] - stored[(c, r["repeat"], "correct_transport")][m])
                                      for r in per[(c, route)]]) for c in classes])
            comps[route][m] = boot(vals)
    headroom = {}
    for ms in MS_SWEEP + (16,):
        headroom[str(ms)] = {}
        for m in metrics:
            if ms == 16:
                vals = np.array([np.mean([sign(m) * (stored[(c, rep, "source_reuse")][m]
                                                     - stored[(c, rep, "correct_transport")][m])
                                          for rep in range(a.repeats)]) for c in classes])
            else:
                vals = np.array([np.mean([sign(m) * (rs[m] - rt[m]) for rs, rt in zip(
                    per[(c, f"source_reuse_ms{ms}")], per[(c, f"transport_ms{ms}")])]) for c in classes])
            headroom[str(ms)][m] = boot(vals)
    means = {f"{route}|{m}": float(np.mean([r[m] for r in rows if r["arm"] == route]))
             for route in comps for m in metrics}
    means.update({f"correct_transport|{m}": float(np.mean(
        [stored[(c, rep, "correct_transport")][m] for c in classes for rep in range(a.repeats)]))
        for m in metrics})
    out = HERE / "work" / f"office_{rel_name}_routes{a.tag}.json"
    out.write_text(json.dumps({
        "relation": rel_name, "source": src_dom, "target": tgt_dom,
        "meta_checkpoint": str(ck_m), "direct_checkpoint": str(ck_d),
        "steps": [step, step_d], "ema": [ema, ema_d], "paired_with": str(test_json),
        "protocol": {k: list(v) if isinstance(v, tuple) else v for k, v in PROTOCOL[rel_name].items()},
        "pairing_check": {"max_sw_gap": max_gap, "per_class": check},
        "predictors": chosen, "heterogeneity": hetero,
        "comparisons_positive_favours_correct_transport": comps,
        "headroom_vs_source_reuse_by_M_S": headroom,
        "means": means, "rows": rows}, indent=1), encoding="utf-8")
    np.savez_compressed(HERE / "work" / f"office_{rel_name}_routes{a.tag}_samples.npz", **samples)
    print(json.dumps({"pairing_max_sw_gap": max_gap, "heterogeneity": hetero,
                      "sw": {r: comps[r]["sw"] for r in comps}}, indent=1))


def cmd_coord(a) -> None:
    """Coordinate-space analysis of one relation, no generation (CPU is enough).

    Heterogeneity of the fitted relation and the N1 predictors (fit_transfer, training classes
    only), then on the held-out test classes: squared error of each route's predicted
    coordinate against z_T = r(every target image of the class), in units of the training
    classes' pairwise spread (the benchmark experiments's unit), and retrieval top-1 (is the
    nearest held-out z_T the requested class?). Source sets: DRAWS random 16-image draws from
    each class's frozen source support pool. Diagnostic only: z_T reads target images.
    """
    import torch
    import coord_transfer as ct
    from episodes.officehome import load_officehome_split
    from posthoc_controls import load_checkpoint

    d = torch.device(a.device)
    rel_name = a.relation
    src_dom, tgt_dom = RELATIONS[rel_name]
    ck = ckpt_path(rel_name, a.ckpt)
    model, enc, tr, cfg, step, ema = load_checkpoint(str(ck), d)
    sp = load_officehome_split(str(MANIFEST))
    names = sp["class_names"]
    loader = bound_loader(rel_name)(sp, "test", d, cfg.model.backbone_kwargs.get("image_size", 64), 4321)
    train_classes = load_train_classes(rel_name) or list(sp["split"]["train"])
    predict, chosen, hetero = fit_transfer(enc, tr, loader, train_classes, src_dom, tgt_dom, names, d)
    pools = load_pools(rel_name)
    test = sp["split"]["test"]
    rng = np.random.default_rng(20261113)
    zt, preds = [], {m: [] for m in ("transport", "source_reuse", "relation_only") + TRANSFER}
    with torch.no_grad():
        for cls in test:
            p = pools[f"test:{cls}"]
            zt.append(enc(loader._fetch(p["target_support_order"] + p["target_query"], False)).cpu().numpy())
            draws = []
            for _ in range(ct.DRAWS):
                ids = rng.choice(p["source_support_pool"], 16, replace=False).tolist()
                draws.append(enc(loader._fetch(ids, False)).cpu().numpy().astype(np.float64))
            draws = np.stack(draws)
            zs_t = torch.tensor(draws, dtype=torch.float32, device=d)
            preds["transport"].append(tr(zs_t, None).cpu().numpy())
            preds["relation_only"].append(tr(torch.zeros_like(zs_t), None).cpu().numpy())
            preds["source_reuse"].append(draws)
            for m in TRANSFER:
                preds[m].append(predict(m, draws))
    zt = np.stack(zt).astype(np.float64)                         # (classes, k)
    # the unit of coord_transfer.py (CIFAR, N1) and of the benchmarks' coord step: mean pairwise
    # squared distance between the evaluated (test) classes' target coordinates
    nt = len(zt)
    unit = float(np.mean([((zt[i] - zt[j]) ** 2).sum() for i in range(nt) for j in range(i + 1, nt)]))
    idx = np.random.default_rng(20261020).integers(0, len(test), (10000, len(test)))
    out_err = {}
    for m, v in preds.items():
        v = np.stack(v)                                          # (classes, draws, k)
        err = (((v - zt[:, None, :]) ** 2).sum(-1) / unit).mean(1)
        dist = ((v[:, :, None, :] - zt[None, None, :, :]) ** 2).sum(-1)   # (classes, draws, classes)
        top1 = (dist.argmin(-1) == np.arange(len(test))[:, None]).mean(1)
        out_err[m] = {"error": {"mean": float(err.mean()), "lo": float(np.percentile(err[idx].mean(1), 2.5)),
                                "hi": float(np.percentile(err[idx].mean(1), 97.5))},
                      "retrieval_top1": {"mean": float(top1.mean()),
                                         "lo": float(np.percentile(top1[idx].mean(1), 2.5)),
                                         "hi": float(np.percentile(top1[idx].mean(1), 97.5))},
                      "per_class_error": dict(zip(test, map(float, err)))}
    out = HERE / "work" / f"office_{rel_name}_coord.json"
    out.write_text(json.dumps({
        "relation": rel_name, "source": src_dom, "target": tgt_dom, "checkpoint": str(ck),
        "step": step, "ema": ema, "draws_per_class": ct.DRAWS, "M_S": 16,
        "n_train_classes": len(train_classes), "predictors": chosen, "heterogeneity": hetero,
        "test": out_err, "chance_retrieval": 1 / len(test), "test_between_class_spread": unit,
        "note": "z_T = r(every target image of the class): diagnostic only. Error unit: the test "
                "classes' mean pairwise squared distance between targets (as coord_transfer.py). "
                "Heterogeneity unit: the same over training classes."}, indent=1), encoding="utf-8")
    print(json.dumps({"heterogeneity": hetero,
                      "test": {m: {"error": v["error"]["mean"], "top1": v["retrieval_top1"]["mean"]}
                               for m, v in out_err.items()}}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("relation", choices=RELATIONS)
    t = sub.add_parser("train")
    t.add_argument("relation", choices=RELATIONS)
    t.add_argument("--steps", type=int, default=None, help="override, smoke tests only")
    t.add_argument("--smoke", action="store_true", help="32x32 images")
    t.add_argument("--device", default=None)
    t.add_argument("--arm", choices=("meta", "direct"), default="meta",
                   help="direct: the CIFAR direct-conditioning objective (lam_tr L_tr + lam_z |z_S|^2)")
    t.add_argument("--verify", action="store_true",
                   help="one update into work/verify/, then compare config and step-1 forward "
                        "quantities with the relation's meta run")
    e = sub.add_parser("evaluate")
    e.add_argument("relation", choices=RELATIONS)
    e.add_argument("--ckpt", default="office_{rel}_film_linear_seed12345_eff64_step50000.pt")
    e.add_argument("--device", default="cuda")
    e.add_argument("--classes", type=int, default=0)
    e.add_argument("--repeats", type=int, default=8)
    e.add_argument("--n-samples", type=int, default=96)
    e.add_argument("--tag", default="")
    g = sub.add_parser("direct", help="G1 gate: decode z_T from abundant target support (N4)")
    g.add_argument("relation", choices=RELATIONS)
    g.add_argument("--ckpt", default="office_{rel}_film_linear_seed12345_eff64_step50000.pt")
    g.add_argument("--device", default="cuda")
    g.add_argument("--classes", type=int, default=0)
    g.add_argument("--n-samples", type=int, default=96)
    g.add_argument("--tag", default="")
    r = sub.add_parser("routes", help="new K_T = 0 routes paired with the E4 rows: direct "
                                      "conditioning, N1 transfer, E5 M_S sweep")
    r.add_argument("relation", choices=RELATIONS)
    r.add_argument("--device", default="cuda")
    r.add_argument("--classes", type=int, default=0)
    r.add_argument("--repeats", type=int, default=8)
    r.add_argument("--n-samples", type=int, default=96)
    r.add_argument("--tag", default="")
    r.add_argument("--meta-ckpt", default=META_CKPT)
    r.add_argument("--direct-ckpt", default=DIRECT_CKPT)
    r.add_argument("--test-json", default="", help="paired E4 output (default office_<rel>_test.json)")
    o = sub.add_parser("coord", help="coordinate-space analysis, no generation (heterogeneity, "
                                     "transport and N1 errors, retrieval)")
    o.add_argument("relation", choices=RELATIONS)
    o.add_argument("--device", default="cpu")
    o.add_argument("--ckpt", default=META_CKPT)
    c = sub.add_parser("checkstep1", help="exact step-1 match of a GPU direct run with its meta run")
    c.add_argument("relation", choices=RELATIONS)
    a = ap.parse_args()
    if a.cmd == "checkstep1":
        log = HERE / "work" / "checkpoints" / f"office_{a.relation}_direct_film_linear_seed12345_eff64_log.jsonl"
        check_step1(log, meta_log(a.relation), exact=True)
        print("exact step-1 match: same weights, episode and noise as the meta run")
        return
    {"pools": cmd_pools, "train": cmd_train, "evaluate": cmd_evaluate,
     "direct": cmd_direct, "routes": cmd_routes, "coord": cmd_coord}[a.cmd](a)


if __name__ == "__main__":
    main()

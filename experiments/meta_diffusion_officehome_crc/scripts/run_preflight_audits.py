"""Frozen CLIP/DINOv2/PLIP audits. Run before any diffusion training."""
from __future__ import annotations

import hashlib
import io
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("META_DIFF_DATA_ROOT", "data"))
CACHE = ROOT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CRC_LABELS = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def model_snapshot(model_name: str) -> str:
    base = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + model_name.replace("/", "--")) / "snapshots"
    snaps = sorted(x.name for x in base.iterdir() if x.is_dir())
    return snaps[-1] if snaps else "unknown"


@torch.inference_mode()
def clip_features(images, model, processor, batch=256):
    out = []
    for i in range(0, len(images), batch):
        inputs = processor(images=images[i:i+batch], return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        feat = model.get_image_features(**inputs)
        if hasattr(feat, "pooler_output"):
            feat = feat.pooler_output
        out.append(feat.float().cpu().numpy())
    return normalize(np.concatenate(out))


@torch.inference_mode()
def dino_features(images, model, processor, batch=256):
    out = []
    for i in range(0, len(images), batch):
        inputs = processor(images=images[i:i+batch], return_tensors="pt")
        pixels = inputs["pixel_values"].to(DEVICE)
        out.append(model(pixel_values=pixels).last_hidden_state[:, 0].float().cpu().numpy())
    return normalize(np.concatenate(out))


def fit_select(Xtr, ytr, Xv, yv, balanced=True):
    rows, best = [], None
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced" if balanced else None,
                                 solver="lbfgs", random_state=12345)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xv)
        score = balanced_accuracy_score(yv, pred)
        rows.append({"C": c, "validation_balanced_accuracy": float(score)})
        if best is None or score > best[0] + 1e-12:
            best = (score, c, clf)
    return best[2], rows, best[1]


def office_images():
    images, domains, labels, ids = [], [], [], []
    for shard in sorted((DATA / "officehome_mirror").glob("*.parquet")):
        table = pq.read_table(shard, columns=["image", "domain", "label"])
        for i, row in enumerate(table.to_pylist()):
            images.append(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
            domains.append(row["domain"]); labels.append(int(row["label"])); ids.append(f"{shard.name}:{i}")
    return images, np.array(domains), np.array(labels), ids


def make_office_sanity(images, domains, labels, names):
    picks = []
    for domain in ("Product", "Clipart"):
        for label in range(5):
            idx = int(np.flatnonzero((domains == domain) & (labels == label))[0]); picks.append((idx, domain, names[label]))
    canvas = Image.new("RGB", (5*160, 2*190), "white")
    draw = ImageDraw.Draw(canvas)
    for j, (idx, domain, name) in enumerate(picks):
        x, y = (j % 5)*160, (j // 5)*190
        im = images[idx].copy(); im.thumbnail((150, 150)); canvas.paste(im, (x+5, y+5))
        draw.text((x+5, y+158), f"{domain}: {name}", fill="black")
    path = ROOT / "officehome/audits/real_image_sanity.png"; path.parent.mkdir(parents=True, exist_ok=True); canvas.save(path)


def audit_office():
    manifest = load_json(ROOT / "officehome/manifests/officehome_manifest.json")
    names = manifest["class_names"]
    images, domains, labels, ids = office_images()
    make_office_sanity(images, domains, labels, names)
    keep = np.isin(domains, ["Product", "Clipart"])
    kept_images = [im for im, ok in zip(images, keep) if ok]
    kd, ky = domains[keep], labels[keep]
    split_of = {c: s for s, cs in manifest["split"].items() for c in cs}
    ks = np.array([split_of[names[int(y)]] for y in ky])

    clip_name = "openai/clip-vit-base-patch32"
    clip = CLIPModel.from_pretrained(clip_name, local_files_only=True).to(DEVICE).eval()
    cp = CLIPProcessor.from_pretrained(clip_name, local_files_only=True)
    cf_path = CACHE / "office_clip_vit_b32.npz"
    if cf_path.exists():
        clip_feat = np.load(cf_path)["features"]
    else:
        clip_feat = clip_features(kept_images, clip, cp)
        np.savez_compressed(cf_path, features=clip_feat, domains=kd, labels=ky)
    display = [x.replace("_", " ") for x in names]
    display[names.index("Postit_Notes")] = "Post-it Notes"
    prompts = [f"{p} {c}" for c in display for p in ("a picture of a", "an image of a", "a photo of a")]
    inp = cp(text=prompts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.inference_mode():
        tf = clip.get_text_features(**inp)
        if hasattr(tf, "pooler_output"): tf = tf.pooler_output
        tf = normalize(tf.float().cpu().numpy()).reshape(len(names), 3, -1).mean(1)
        tf = normalize(tf)
    pred = (clip_feat @ tf.T).argmax(1)
    semantic = {}
    for split in ("val", "test"):
        for domain in ("Product", "Clipart"):
            m = (ks == split) & (kd == domain)
            per = {names[i]: float((pred[m & (ky == i)] == i).mean()) for i in range(len(names)) if np.any(m & (ky == i))}
            semantic[f"{split}_{domain}"] = {"n": int(m.sum()), "accuracy": float((pred[m] == ky[m]).mean()), "per_class": per}
    test_clip = semantic["test_Clipart"]
    semantic_pass = test_clip["accuracy"] >= .60 and sum(v >= .30 for v in test_clip["per_class"].values()) >= int(np.ceil(.8*len(test_clip["per_class"])))
    del clip; torch.cuda.empty_cache()

    dino_name = "facebook/dinov2-small"
    dino = AutoModel.from_pretrained(dino_name, local_files_only=True).to(DEVICE).eval()
    dp = AutoImageProcessor.from_pretrained(dino_name, local_files_only=True)
    df_path = CACHE / "office_dinov2_small.npz"
    if df_path.exists():
        dino_feat = np.load(df_path)["features"]
    else:
        dino_feat = dino_features(kept_images, dino, dp)
        np.savez_compressed(df_path, features=dino_feat, domains=kd, labels=ky)
    ydom = (kd == "Clipart").astype(int)
    clf, grid, chosen = fit_select(dino_feat[ks == "train"], ydom[ks == "train"], dino_feat[ks == "val"], ydom[ks == "val"])
    test_mask = ks == "test"; dom_pred = clf.predict(dino_feat[test_mask])
    domain_result = {
        "grid": grid, "chosen_C": chosen, "n_test": int(test_mask.sum()),
        "accuracy": float(accuracy_score(ydom[test_mask], dom_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(ydom[test_mask], dom_pred)),
        "confusion": confusion_matrix(ydom[test_mask], dom_pred, labels=[0, 1]).tolist(),
    }
    domain_pass = domain_result["accuracy"] >= .90
    alignment = {}
    for split in ("val", "test"):
        class_ids = [names.index(c) for c in manifest["split"][split]]
        pc = np.stack([normalize(dino_feat[(ks == split) & (kd == "Product") & (ky == i)].mean(0, keepdims=True))[0] for i in class_ids])
        cc = np.stack([normalize(dino_feat[(ks == split) & (kd == "Clipart") & (ky == i)].mean(0, keepdims=True))[0] for i in class_ids])
        sim = cc @ pc.T; ranks = [int(np.where(np.argsort(-sim[j]) == j)[0][0]) + 1 for j in range(len(class_ids))]
        same = np.diag(sim); diff = sim[~np.eye(len(class_ids), dtype=bool)]
        alignment[split] = {"same_class_top1": float(np.mean(np.array(ranks) == 1)), "median_rank": float(np.median(ranks)),
                            "mean_same_similarity": float(same.mean()), "mean_different_similarity": float(diff.mean()),
                            "gap": float(same.mean()-diff.mean()), "ranks": dict(zip(manifest["split"][split], ranks))}
    result = {
        "models": {clip_name: model_snapshot(clip_name), dino_name: model_snapshot(dino_name)},
        "semantic": semantic, "O-G2a_pass": bool(semantic_pass), "domain": domain_result,
        "O-G2b_pass": bool(domain_pass), "alignment": alignment,
    }
    write_json(ROOT / "officehome/audits/preflight.json", result)
    print("OFFICE", json.dumps({"O-G2a": semantic_pass, "clipart_test": test_clip["accuracy"], "O-G2b": domain_pass, "domain_acc": domain_result["accuracy"], "alignment": alignment["test"]}))


def audit_crc():
    manifest = load_json(ROOT / "crc/manifests/pathmnist_manifest.json")
    npz = np.load(DATA / "pathmnist/pathmnist_64.npz")
    arrays = [npz["train_images"], npz["val_images"], npz["test_images"]]
    labels = np.concatenate([npz["train_labels"].reshape(-1), npz["val_labels"].reshape(-1), npz["test_labels"].reshape(-1)]).astype(int)
    split = np.array(["train"]*len(arrays[0]) + ["val"]*len(arrays[1]) + ["test"]*len(arrays[2]))
    cache = CACHE / "crc_plip_features.npy"
    plip_name = "vinid/plip"
    model = CLIPModel.from_pretrained(plip_name, local_files_only=True).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(plip_name, local_files_only=True)
    if cache.exists():
        feat = np.load(cache)
    else:
        chunks = []
        for si, a in enumerate(arrays):
            for start in range(0, len(a), 2048):
                ims = [Image.fromarray(x) for x in a[start:start+2048]]
                chunks.append(clip_features(ims, model, proc, batch=256))
                print(f"CRC PLIP split={si} {min(start+2048,len(a))}/{len(a)}", flush=True)
        feat = np.concatenate(chunks).astype(np.float32)
        np.save(cache, feat)
    n_source = len(arrays[0]) + len(arrays[1])
    ev = manifest["evaluator_exclusions"]
    tr_idx = np.array([i for c in CRC_LABELS for i in ev[c]["train"]])
    va_idx = np.array([i for c in CRC_LABELS for i in ev[c]["source_val"]])
    sem, grid, chosen = fit_select(feat[tr_idx], labels[tr_idx], feat[va_idx], labels[va_idx])
    src_pred = sem.predict(feat[va_idx]); tgt_idx = np.arange(n_source, len(feat)); tgt_pred = sem.predict(feat[tgt_idx])
    recalls = recall_score(labels[tgt_idx], tgt_pred, labels=list(range(9)), average=None)
    semantic = {"grid": grid, "chosen_C": chosen, "source_val_accuracy": float(accuracy_score(labels[va_idx], src_pred)),
                "source_val_balanced_accuracy": float(balanced_accuracy_score(labels[va_idx], src_pred)),
                "target_n": int(len(tgt_idx)), "target_accuracy": float(accuracy_score(labels[tgt_idx], tgt_pred)),
                "target_balanced_accuracy": float(balanced_accuracy_score(labels[tgt_idx], tgt_pred)),
                "target_per_class_recall": dict(zip(CRC_LABELS, recalls.tolist())),
                "target_confusion": confusion_matrix(labels[tgt_idx], tgt_pred, labels=list(range(9))).tolist()}
    semantic_pass = semantic["target_balanced_accuracy"] >= .80 and bool(np.all(recalls >= .50))

    rng = np.random.default_rng(8765)
    domain_folds, all_true, all_pred = [], [], []
    alignment_folds = []
    for fold in manifest["folds"]:
        def select(classes, per_domain, full_target=False):
            src, tgt = [], []
            for c in classes:
                lab = CRC_LABELS.index(c)
                si = np.flatnonzero((np.arange(len(labels)) < n_source) & (labels == lab))
                ti = np.flatnonzero((np.arange(len(labels)) >= n_source) & (labels == lab))
                src.extend(rng.permutation(si)[:min(per_domain, len(si))].tolist())
                tgt.extend((ti if full_target else rng.permutation(ti)[:min(per_domain, len(ti))]).tolist())
            return np.array(src), np.array(tgt)
        s_tr, t_tr = select(fold["train"], 512); tr = np.r_[s_tr, t_tr]; ytr = np.r_[np.zeros(len(s_tr), int), np.ones(len(t_tr), int)]
        s_va, t_va = select(fold["val"], 512); va = np.r_[s_va, t_va]; yva = np.r_[np.zeros(len(s_va), int), np.ones(len(t_va), int)]
        clf, dgrid, dc = fit_select(feat[tr], ytr, feat[va], yva)
        s_te, t_te = select(fold["test"], 10**9, full_target=True)
        # Equalize source to the actual target count within each tissue for balanced held-out evaluation.
        src_equal = []
        for c in fold["test"]:
            lab = CRC_LABELS.index(c); ti = np.flatnonzero((np.arange(len(labels)) >= n_source) & (labels == lab)); si = np.flatnonzero((np.arange(len(labels)) < n_source) & (labels == lab))
            src_equal.extend(rng.permutation(si)[:len(ti)].tolist())
        te = np.r_[np.array(src_equal), t_te]; yte = np.r_[np.zeros(len(src_equal), int), np.ones(len(t_te), int)]
        pred = clf.predict(feat[te]); bal = balanced_accuracy_score(yte, pred)
        domain_folds.append({"fold": fold["fold"], "grid": dgrid, "chosen_C": dc, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "balanced_accuracy": float(bal), "confusion": confusion_matrix(yte, pred, labels=[0,1]).tolist()})
        all_true.extend(yte.tolist()); all_pred.extend(pred.tolist())
        classes = fold["train"] + fold["val"]
        class_ids = [CRC_LABELS.index(c) for c in classes]
        sc = np.stack([normalize(feat[(np.arange(len(labels)) < n_source) & (labels == i)].mean(0, keepdims=True))[0] for i in class_ids])
        tc = np.stack([normalize(feat[(np.arange(len(labels)) >= n_source) & (labels == i)].mean(0, keepdims=True))[0] for i in class_ids])
        sim = tc @ sc.T; ranks = [int(np.where(np.argsort(-sim[j]) == j)[0][0])+1 for j in range(len(class_ids))]
        same=np.diag(sim); diff=sim[~np.eye(len(class_ids),dtype=bool)]
        alignment_folds.append({"fold": fold["fold"], "classes": classes, "same_class_top1": float(np.mean(np.array(ranks)==1)), "median_rank": float(np.median(ranks)), "mean_same_similarity": float(same.mean()), "mean_different_similarity": float(diff.mean()), "gap": float(same.mean()-diff.mean()), "ranks": dict(zip(classes,ranks))})
    pooled = float(balanced_accuracy_score(all_true, all_pred)); failures = sum(x["balanced_accuracy"] < .70 for x in domain_folds)
    stop = failures >= 2
    result = {"model": {plip_name: model_snapshot(plip_name)}, "semantic": semantic, "C-G4a_pass": bool(semantic_pass),
              "domain_folds": domain_folds, "pooled_domain_balanced_accuracy": pooled, "folds_below_70pct": failures,
              "C-G4b_decision": "FAIL—STOP CRC FULL DIFFUSION" if stop else "PASS—CONTINUE", "alignment": alignment_folds}
    write_json(ROOT / "crc/audits/preflight.json", result)
    print("CRC", json.dumps({"C-G4a": semantic_pass, "semantic_bal_acc": semantic["target_balanced_accuracy"], "fold_domain": [x["balanced_accuracy"] for x in domain_folds], "pooled": pooled, "decision": result["C-G4b_decision"]}))


if __name__ == "__main__":
    audit_office()
    audit_crc()

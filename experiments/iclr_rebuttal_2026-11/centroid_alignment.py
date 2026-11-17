"""Class-centroid alignment of generated samples on DomainNet (evaluation only; note of 17 Nov 2026).

Question: do samples generated from the correct source align with the requested target class more
than samples from the controls, although per-image identity is low?

Fixed before any result was read:
  * data: the 240 stored test episodes (20 held-out classes x 3 relations x 4 repeats), 96 stored
    samples per route. Nothing is sampled or trained here; no file of the benchmark experiments is edited.
  * routes: Meta-Diff transport / wrong_source / relation_only / source_reuse; transport-free control
    source / wrong_source / relation_only.
  * features: the two frozen extractors of bench_score.Features with their preprocessing unchanged.
    Primary: CLIP ViT-B/32 image features (the space of the identity probe). Secondary: DINOv2-small CLS.
  * centroid: mean of the L2-normalised features. Generated: all 4 x 96 = 384 samples of one
    (route, class, relation). Real: the 50 target-query images of the (class, relation).
  * primary metric (margin): cosine(generated centroid, real centroid of the requested class) minus the
    mean cosine to the real centroids of the other 19 held-out classes of the same target domain.
  * complementary: top-1 centroid retrieval among the 20 classes; the stored requested-class identity.
  * statistics: paired differences per class. A class's value is the mean over its three relations
    (pooled) or its value in one relation. 95% percentile intervals, 10,000 resamples of the 20 classes.

Supplementary (not in the note): the same margin for single episodes (96 samples), and, for the
wrong-source routes, the margin towards the class whose source images were actually given.

usage:  python centroid_alignment.py features [--episodes N]     (GPU)
        python centroid_alignment.py summarise                   (CPU)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "iclr_rebuttal_2026-11_benchmarks"
DN = BENCH / "work" / "domainnet"
OUT = HERE / "work" / "centroid"
ROUTES = [  # label, sample folder, arm (file suffix and arm of the stored rows), array in the archive
    ("meta.transport", "e3_test", "meta", "transport"),
    ("meta.wrong_source", "e3_test", "meta", "wrong_source"),
    ("meta.relation_only", "e3_test", "meta", "relation_only"),
    ("meta.source_reuse", "e3_test", "meta", "source_reuse"),
    ("tfree.source", "e3_tfree_test", "tfree", "source"),
    ("tfree.wrong_source", "e3_tfree_test", "tfree", "wrong_source"),
    ("tfree.relation_only", "e3_tfree_test", "tfree", "relation_only"),
]
LABELS = [r[0] for r in ROUTES]
ROWS = {"meta": "e3_test_rows.jsonl", "tfree": "e3_tfree_test_rows.jsonl"}
DOMAINS = ("clipart", "painting", "sketch")
ENCODERS = {"clip": 512, "dino": 384}
N_CLS, N_REL, N_REP, N_GEN, N_REAL = 20, 3, 4, 96, 50
N_BOOT, BOOT_SEED = 10000, 20261117
PAIRS = [("meta.transport", "meta.wrong_source"), ("meta.transport", "meta.relation_only"),
         ("meta.transport", "meta.source_reuse"), ("tfree.source", "tfree.wrong_source"),
         ("tfree.source", "tfree.relation_only"), ("tfree.source", "meta.transport")]


def stored_rows() -> dict:
    out = {}
    for arm, name in ROWS.items():
        with (DN / "eval" / name).open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["arm"] == arm and r["K_T"] == 0:
                    key = (arm, r["route"], r["episode_id"])
                    assert key not in out, key
                    out[key] = r
    return out


def class_names() -> list[str]:
    ev = json.loads((DN / "evaluator" / "evaluator_test.json").read_text(encoding="utf-8"))
    assert len(ev["classes"]) == N_CLS and ev["domains"][1:] == list(DOMAINS), ev["domains"]
    return ev["classes"]


# ------------------------------------------------------------------------------------- features
def features(a) -> None:
    sys.path.insert(0, str(BENCH))
    import bench_score as bs                                    # sets the offline model cache
    classes = class_names()
    z = np.load(DN / "evaluator" / "evaluator_test.npz")
    pW, pb, dW, db = z["probe_W"], z["probe_b"], z["dom_W"], z["dom_b"]
    stored = stored_rows()
    F = bs.Features("cuda")
    fns = {"clip": F.clip_feats, "dino": F.dino_feats}
    t0 = time.time()

    # The stored reference features were extracted on the CPU (they equal a CPU extraction exactly and
    # differ from a GPU one by up to 1e-2 in a component; measured 17 Nov). Generated and real images
    # must go through the identical extractor here, so the real features are re-extracted from the
    # stored pixels on the same device as the generated ones; the stored ones only confirm the pairing.
    refs = np.load(DN / "evaluator" / "refs_test.npz")
    real = {e: np.zeros((N_CLS, N_REL, N_REAL, d), np.float32) for e, d in ENCODERS.items()}
    ref_gap, ref_cos = 0.0, 1.0
    for ci, cls in enumerate(classes):
        for c in range(N_REL):
            pix = refs["pix:%s:%d" % (cls, c)]
            assert pix.shape == (N_REAL, 64, 64, 3) and pix.dtype == np.uint8, pix.shape
            for e in ENCODERS:
                st, new = refs["%s:%s:%d" % (e, cls, c)], fns[e](pix)
                ref_gap = max(ref_gap, float(np.abs(st - new).max()))
                ref_cos = min(ref_cos, float((st * new).sum(1).min()))
                real[e][ci, c] = new
    print("real references: 60 cells re-extracted on this device; against the stored CPU features: largest component gap %.2e, "
          "smallest per-image cosine %.6f" % (ref_gap, ref_cos), flush=True)
    assert ref_cos > 0.999, ref_cos

    eps = [(ci, c, r) for ci in range(N_CLS) for c in range(N_REL) for r in range(N_REP)]
    if a.episodes:
        eps = eps[:a.episodes]
    gen = {e: np.zeros((len(ROUTES), N_CLS, N_REL, N_REP, N_GEN, d), np.float32) for e, d in ENCODERS.items()}
    partner = np.full((N_CLS, N_REL, N_REP), -1, np.int64)
    gaps = []
    for n, (ci, c, r) in enumerate(eps):
        cls, dom = classes[ci], DOMAINS[c]
        eid = "domainnet:test:%s:%s:r%d" % (cls, dom, r)
        files = {}
        for k, (label, folder, arm, arr) in enumerate(ROUTES):
            if arm not in files:
                files[arm] = np.load(DN / "samples" / folder / ("domainnet__test__%s__%s__r%d__%s.npz" % (cls, dom, r, arm)))
                ep = json.loads(str(files[arm]["meta"]))["episode"]
                assert (ep["episode_id"], ep["class_index"], ep["relation"], ep["repeat"]) == (eid, ci, c, r), ep["episode_id"]
                p = classes.index(ep["partner_class"])
                assert p != ci and partner[ci, c, r] in (-1, p), (eid, p)
                partner[ci, c, r] = p
            x = files[arm][arr]
            assert x.shape == (N_GEN, 64, 64, 3) and x.dtype == np.uint8, (label, x.shape)
            fc, fd = fns["clip"](x), fns["dino"](x)
            gen["clip"][k, ci, c, r], gen["dino"][k, ci, c, r] = fc, fd
            row = stored[(arm, arr, eid)]
            top1 = float(((fc @ pW.T + pb).argmax(1) == ci).mean())
            share = float(((fd @ dW.T + db).argmax(1) == c + 1).mean())
            gaps.append((abs(top1 - row["class_top1"]), abs(share - row["target_share"])))
        if (n + 1) % 20 == 0 or n + 1 == len(eps):
            print("episode %d of %d, %.0f s" % (n + 1, len(eps), time.time() - t0), flush=True)
    g = np.asarray(gaps)
    exact = (g < 1e-9).mean(0)
    print("stored scores reproduced from the new features: identity exact in %.2f%% of %d rows (largest gap %.4f); "
          "target share exact in %.2f%% (largest gap %.4f)" % (100 * exact[0], len(g), g[:, 0].max(), 100 * exact[1], g[:, 1].max()), flush=True)
    assert exact.min() >= 0.98 and g.max() <= 2.0 / N_GEN + 1e-9, (exact, g.max())
    if a.episodes:
        print("smoke run: nothing saved")
        return
    assert (partner >= 0).all()
    OUT.mkdir(parents=True, exist_ok=True)
    for e in ENCODERS:
        np.save(OUT / ("gen_%s.npy" % e), gen[e])
        np.save(OUT / ("real_%s.npy" % e), real[e])
    (OUT / "index.json").write_text(json.dumps(dict(
        classes=classes, domains=list(DOMAINS), routes=LABELS, partner=partner.tolist(),
        shape="gen: route, class, relation, repeat, sample, dim; real: class, relation, image, dim",
        checks=dict(ref_gap_to_stored_cpu=ref_gap, ref_min_cosine_to_stored_cpu=ref_cos, rows=int(len(g)), identity_exact=float(exact[0]), share_exact=float(exact[1]),
                    identity_gap_max=float(g[:, 0].max()), share_gap_max=float(g[:, 1].max())),
        seconds=time.time() - t0), indent=1), encoding="utf-8")
    print("saved to", OUT, flush=True)


# ------------------------------------------------------------------------------------ summarise
def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def margin(g, r, target=None):
    """g: (20, d) generated centroids, r: (20, d) real centroids of one target domain."""
    S = unit(g) @ unit(r).T
    tgt = np.arange(N_CLS) if target is None else np.asarray(target)
    own = S[np.arange(N_CLS), tgt]
    return own - (S.sum(1) - own) / (N_CLS - 1), (S.argmax(1) == tgt).astype(np.float64)


def boot(v, idx):
    m = v[idx].mean(1)
    return dict(mean=float(v.mean()), lo=float(np.quantile(m, 0.025)), hi=float(np.quantile(m, 0.975)))


def summarise(a) -> None:
    index = json.loads((OUT / "index.json").read_text(encoding="utf-8"))
    assert index["routes"] == LABELS
    classes, partner = index["classes"], np.asarray(index["partner"])
    idx = np.random.default_rng(BOOT_SEED).integers(0, N_CLS, size=(N_BOOT, N_CLS))
    table = {}                                                   # name -> (20, 3) per class and relation
    for e in ENCODERS:
        gen = np.load(OUT / ("gen_%s.npy" % e)).astype(np.float64)
        real = np.load(OUT / ("real_%s.npy" % e)).astype(np.float64)
        assert gen.shape == (len(ROUTES), N_CLS, N_REL, N_REP, N_GEN, ENCODERS[e]) and real.shape[:3] == (N_CLS, N_REL, N_REAL)
        gen, real = unit(gen), unit(real)
        rc = real.mean(2)                                        # (20, 3, d)
        pooled = gen.reshape(len(ROUTES), N_CLS, N_REL, N_REP * N_GEN, -1).mean(3)
        single = gen.mean(4)                                     # (route, 20, 3, 4, d)
        for k, label in enumerate(LABELS):
            mg, hit, mg1, mgp = (np.zeros((N_CLS, N_REL)) for _ in range(4))
            for c in range(N_REL):
                mg[:, c], hit[:, c] = margin(pooled[k, :, c], rc[:, c])
                for r in range(N_REP):
                    mg1[:, c] += margin(single[k, :, c, r], rc[:, c])[0] / N_REP
                    if label.endswith("wrong_source"):
                        mgp[:, c] += margin(single[k, :, c, r], rc[:, c], partner[:, c, r])[0] / N_REP
            table["%s|margin|%s" % (e, label)] = mg
            table["%s|retrieval|%s" % (e, label)] = hit
            table["%s|margin_single|%s" % (e, label)] = mg1
            if label.endswith("wrong_source"):
                table["%s|margin_single_to_given_source|%s" % (e, label)] = mgp
        ha, hb = real[:, :, 0::2].mean(2), real[:, :, 1::2].mean(2)   # real images, split halves
        mg, hit = np.zeros((N_CLS, N_REL)), np.zeros((N_CLS, N_REL))
        for c in range(N_REL):
            mg[:, c], hit[:, c] = margin(ha[:, c], hb[:, c])
        table["%s|margin|real.split_half" % e], table["%s|retrieval|real.split_half" % e] = mg, hit
    stored = stored_rows()
    for k, (label, _, arm, arr) in enumerate(ROUTES):
        ident = np.zeros((N_CLS, N_REL))
        for ci, cls in enumerate(classes):
            for c, dom in enumerate(DOMAINS):
                ident[ci, c] = np.mean([stored[(arm, arr, "domainnet:test:%s:%s:r%d" % (cls, dom, r))]["class_top1"] for r in range(N_REP)])
        table["probe|identity|%s" % label] = ident

    scopes = [("pooled", None)] + [(d, c) for c, d in enumerate(DOMAINS)]
    val = lambda t, c: t.mean(1) if c is None else t[:, c]
    levels, paired = {}, {}
    for name, t in table.items():
        for scope, c in scopes:
            levels["%s|%s" % (name, scope)] = boot(val(t, c), idx)
    for name in list(table):
        enc, metric, label = name.split("|")
        for x, y in PAIRS:
            if label == x and "%s|%s|%s" % (enc, metric, y) in table:
                d = t_x = table[name] - table["%s|%s|%s" % (enc, metric, y)]
                for scope, c in scopes:
                    paired["%s|%s|%s minus %s|%s" % (enc, metric, x, y, scope)] = boot(val(d, c), idx)
    for e in ENCODERS:                                           # wrong-source samples: given source class against requested class
        for arm in ("meta", "tfree"):
            d = table["%s|margin_single_to_given_source|%s.wrong_source" % (e, arm)] - table["%s|margin_single|%s.wrong_source" % (e, arm)]
            for scope, c in scopes:
                paired["%s|margin_single|%s.wrong_source: given source class minus requested class|%s" % (e, arm, scope)] = boot(val(d, c), idx)
    out = dict(config=dict(n_boot=N_BOOT, boot_seed=BOOT_SEED, unit="class (20), relations paired within class",
                           primary="clip", secondary="dino", generated_per_centroid=N_REP * N_GEN, real_per_centroid=N_REAL,
                           sampler="50 DDIM steps (stored samples)", checks=index["checks"]),
               levels=levels, paired=paired, per_class={k: v.tolist() for k, v in table.items()})
    (OUT / "centroid_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    f3 = lambda v, s=1.0, nd=4: ("%+." + str(nd) + "f [%+." + str(nd) + "f, %+." + str(nd) + "f]") % (v["mean"] * s, v["lo"] * s, v["hi"] * s)
    L = ["# Class-centroid alignment on DomainNet (20 held-out classes, 3 relations)", "",
         "Intervals: 95%, bootstrap over the 20 classes, relations paired within class. Stored samples, 50 DDIM steps.", ""]
    for e, title in (("clip", "CLIP ViT-B/32 (primary)"), ("dino", "DINOv2-small (secondary)")):
        L += ["## " + title, "", "| route | margin (pooled) | top-1 retrieval | margin, single episodes |", "|---|---|---|---|"]
        for label in LABELS + ["real.split_half"]:
            one = f3(levels["%s|margin_single|%s|pooled" % (e, label)]) if label in LABELS else "n/a"
            L.append("| %s | %s | %.1f%% | %s |" % (label, f3(levels["%s|margin|%s|pooled" % (e, label)]),
                                                 100 * levels["%s|retrieval|%s|pooled" % (e, label)]["mean"], one))
        L += ["", "| paired difference | pooled | clipart | painting | sketch |", "|---|---|---|---|---|"]
        for key in sorted(k for k in paired if k.startswith(e + "|") and k.endswith("|pooled")):
            base = key[:-len("|pooled")]
            L.append("| %s | %s |" % (base.split("|", 1)[1], " | ".join(f3(paired[base + "|" + s]) for s, _ in scopes)))
        L.append("")
    L += ["## Stored requested-class identity (CLIP linear probe), percentage points", "", "| route | identity |", "|---|---|"]
    for label in LABELS:
        L.append("| %s | %s |" % (label, f3(levels["probe|identity|%s|pooled" % label], 100, 2)))
    L += ["", "| paired difference | pooled |", "|---|---|"]
    for key in sorted(k for k in paired if k.startswith("probe|") and k.endswith("|pooled")):
        L.append("| %s | %s |" % (key.split("|")[2], f3(paired[key], 100, 2)))
    (OUT / "centroid_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--episodes", type=int, default=0, help="smoke: only the first N episodes, nothing saved")
    sub.add_parser("summarise")
    a = ap.parse_args()
    {"features": features, "summarise": summarise}[a.cmd](a)

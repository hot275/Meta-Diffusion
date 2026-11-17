"""Independent recomputation of centroid_summary.json from the cached features (CPU).

A different code path from centroid_alignment.summarise: explicit loops over route, relation and class,
identity re-read from the result rows, and a bootstrap with another seed and twice the resamples.
Every check is an assertion.
"""
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "centroid"
DN = HERE.parent / "iclr_rebuttal_2026-11_benchmarks" / "work" / "domainnet"
S = json.loads((OUT / "centroid_summary.json").read_text(encoding="utf-8"))
IDX = json.loads((OUT / "index.json").read_text(encoding="utf-8"))
routes, classes, domains = IDX["routes"], IDX["classes"], IDX["domains"]
partner = np.asarray(IDX["partner"])
assert len(routes) == 7 and len(classes) == 20 and domains == ["clipart", "painting", "sketch"]
print("feature checks recorded at extraction:", IDX["checks"])
assert IDX["checks"]["rows"] == 7 * 240 and IDX["checks"]["identity_exact"] == 1.0 and IDX["checks"]["share_exact"] == 1.0


def cosine(u, v):
    return float(np.dot(u, v) / np.sqrt(np.dot(u, u) * np.dot(v, v)))


worst = 0.0
n_cells = 0
for enc in ("clip", "dino"):
    gen = np.load(OUT / ("gen_%s.npy" % enc), mmap_mode="r")
    real = np.load(OUT / ("real_%s.npy" % enc))
    assert np.isfinite(real).all() and abs(np.linalg.norm(real, axis=-1) - 1).max() < 1e-4
    for k, label in enumerate(routes):
        block = np.asarray(gen[k], dtype=np.float64)                    # class, relation, repeat, sample, dim
        assert np.isfinite(block).all() and abs(np.linalg.norm(block, axis=-1) - 1).max() < 1e-4, label
        for c in range(3):
            rc = []
            for j in range(20):
                v = np.zeros(real.shape[-1])
                for i in range(50):
                    x = real[j, c, i].astype(np.float64)
                    v += x / np.sqrt(np.dot(x, x))
                rc.append(v / 50)
            for ci in range(20):
                x = block[ci, c].reshape(4 * 96, -1)
                g = (x / np.sqrt((x * x).sum(1))[:, None]).sum(0) / 384
                sims = [cosine(g, rc[j]) for j in range(20)]
                m = sims[ci] - sum(s for j, s in enumerate(sims) if j != ci) / 19
                hit = float(max(range(20), key=lambda j: sims[j]) == ci)
                worst = max(worst, abs(m - S["per_class"]["%s|margin|%s" % (enc, label)][ci][c]))
                assert hit == S["per_class"]["%s|retrieval|%s" % (enc, label)][ci][c], (enc, label, ci, c)
                # single episodes
                m1, mp = 0.0, 0.0
                for r in range(4):
                    y = block[ci, c, r]
                    g1 = (y / np.sqrt((y * y).sum(1))[:, None]).mean(0)
                    s1 = [cosine(g1, rc[j]) for j in range(20)]
                    m1 += (s1[ci] - sum(s for j, s in enumerate(s1) if j != ci) / 19) / 4
                    p = int(partner[ci, c, r])
                    mp += (s1[p] - sum(s for j, s in enumerate(s1) if j != p) / 19) / 4
                worst = max(worst, abs(m1 - S["per_class"]["%s|margin_single|%s" % (enc, label)][ci][c]))
                if label.endswith("wrong_source"):
                    worst = max(worst, abs(mp - S["per_class"]["%s|margin_single_to_given_source|%s" % (enc, label)][ci][c]))
                n_cells += 1
print("margins and retrieval recomputed for %d (encoder, route, class, relation) cells; largest gap %.2e" % (n_cells, worst))
assert n_cells == 2 * 7 * 60 and worst < 1e-9, worst

# identity, re-read from the rows
acc = defaultdict(list)
for arm, name in (("meta", "e3_test_rows.jsonl"), ("tfree", "e3_tfree_test_rows.jsonl")):
    for line in (DN / "eval" / name).open(encoding="utf-8"):
        r = json.loads(line)
        if r["arm"] == arm and r["K_T"] == 0:
            acc[("%s.%s" % (arm, r["route"]), r["class_name"], r["target_domain"])].append(r["class_top1"])
gap = 0.0
for label in routes:
    for ci, cls in enumerate(classes):
        for c, dom in enumerate(domains):
            v = acc[(label, cls, dom)]
            assert len(v) == 4, (label, cls, dom, len(v))
            gap = max(gap, abs(sum(v) / 4 - S["per_class"]["probe|identity|%s" % label][ci][c]))
print("identity per (route, class, relation) re-read from the rows; largest gap %.2e" % gap)
assert gap < 1e-12

# bootstrap with another seed
rng = np.random.default_rng(987654321)
idx = rng.integers(0, 20, size=(20000, 20))
scopes = {"pooled": None, "clipart": 0, "painting": 1, "sketch": 2}
checked, flips, wide = 0, [], {}                     # wide: metric -> (largest relative move, key, absolute move)
for key, v in S["paired"].items():
    left, scope = key.rsplit("|", 1)
    enc, metric, comp = left.split("|", 2)
    if ": given source class minus requested class" in comp:
        arm = comp.split(".")[0]
        d = (np.asarray(S["per_class"]["%s|margin_single_to_given_source|%s.wrong_source" % (enc, arm)])
             - np.asarray(S["per_class"]["%s|margin_single|%s.wrong_source" % (enc, arm)]))
    else:
        x, y = comp.split(" minus ")
        d = np.asarray(S["per_class"]["%s|%s|%s" % (enc, metric, x)]) - np.asarray(S["per_class"]["%s|%s|%s" % (enc, metric, y)])
    val = d.mean(1) if scopes[scope] is None else d[:, scopes[scope]]
    assert abs(val.mean() - v["mean"]) < 1e-12, key
    m = val[idx].mean(1)
    lo, hi = np.quantile(m, 0.025), np.quantile(m, 0.975)
    width = v["hi"] - v["lo"]
    if width > 0:
        move = max(abs(lo - v["lo"]), abs(hi - v["hi"]))
        if move / width > wide.get(metric, (0.0,))[0]:
            wide[metric] = (move / width, key, move)
    if (lo > 0 or hi < 0) != (v["lo"] > 0 or v["hi"] < 0):
        flips.append((key, v["lo"], v["hi"], float(lo), float(hi)))
    checked += 1
print("%d paired differences: means equal under another seed" % checked)
for metric, (rel, key, move) in sorted(wide.items()):
    print("   %-14s interval ends move by at most %.1f%% of the interval width (absolute %.5f) | %s" % (metric, 100 * rel, move, key))
print("differences whose resolved status depends on the bootstrap seed:", flips or "none")
# margins and identity are continuous: the ends must be stable. Top-1 retrieval of a class is 0 or 1, so a
# class value lies on a grid of 1/3 (pooled) and a bootstrap mean on a grid of 1/60 (pooled) or 1/20 (one
# relation); an interval end can only move by whole grid steps, which is checked instead.
for metric, (rel, key, move) in wide.items():
    if metric == "retrieval":
        step = 1.0 / 60 if key.endswith("|pooled") else 1.0 / 20
        assert move <= step + 1e-12, (key, move)
    else:
        assert rel < 0.06, (metric, key, rel)
assert not flips, flips
print("ALL CHECKS PASSED")

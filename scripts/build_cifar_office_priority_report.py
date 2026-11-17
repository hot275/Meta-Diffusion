"""Audit and summarize the completed CIFAR/Office experimental priorities.

This intentionally refuses partial runs and never edits the historical reports.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
OFFICE = REPO / "experiments/meta_diffusion_officehome_crc/officehome/priority_diagnostics_v1"
CAPACITY = REPO / "experiments/meta_diffusion_officehome_crc/officehome/class_capacity_v1"
CIFAR = REPO / "artifacts/cifar_priority7_v1"
OUT = REPO / "artifacts/cifar_office_priority_diagnostics_v1/REPORT.md"
RELATIONS = ("gaussian_blur", "gaussian_noise", "contrast")


def read(path):
    if not path.exists():
        raise FileNotFoundError(f"Experiment incomplete: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ci(xs, seed=20260924):
    a = np.asarray(xs, dtype=float)
    rng = np.random.default_rng(seed)
    b = a[rng.integers(0, len(a), (10000, len(a)))].mean(1)
    return float(a.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def independent_difference(xs, ys, seed=20260924):
    """Mean xs minus ys; classes are disjoint and sampled independently."""
    a, b = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    rng = np.random.default_rng(seed)
    boot_a = a[rng.integers(0, len(a), (10000, len(a)))].mean(1)
    boot_b = b[rng.integers(0, len(b), (10000, len(b)))].mean(1)
    delta = boot_a - boot_b
    return float(a.mean()-b.mean()), float(np.quantile(delta, .025)), float(np.quantile(delta, .975))


def pct(x): return f"{100*x:.2f}%"


def interval(x, percent=False):
    m, lo, hi = x
    if percent: return f"{100*m:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}]"
    return f"{m:+.5f} [{lo:+.5f}, {hi:+.5f}]"


def audit():
    o_cfg = read(OFFICE / "config.json")
    c_cfg = read(CIFAR / "config.json")
    cap_cfg = read(CAPACITY / "settings.json")
    if sha256(o_cfg["checkpoint"]) != o_cfg["checkpoint_sha256"] or sha256(c_cfg["checkpoint"]) != c_cfg["checkpoint_sha256"]:
        raise AssertionError("Frozen checkpoint hash mismatch")
    if sha256(REPO / "experiments/meta_diffusion_officehome_crc/officehome/manifests/officehome_manifest.json") != o_cfg["manifest_sha256"]:
        raise AssertionError("Office manifest hash mismatch")
    if sha256(c_cfg["split"]) != c_cfg["split_sha256"]:
        raise AssertionError("CIFAR split hash mismatch")
    if sha256(cap_cfg["base_checkpoint"]) != cap_cfg["base_sha256"] or cap_cfg["base_sha256"] != o_cfg["checkpoint_sha256"]:
        raise AssertionError("Capacity control was not tied to the compliant Office checkpoint")
    if cap_cfg["manifest_sha256"] != o_cfg["manifest_sha256"]:
        raise AssertionError("Capacity control manifest mismatch")
    if (o_cfg["samples"], o_cfg["ddim_steps"], o_cfg["retrieval_repeats"]) != (96,50,20):
        raise AssertionError("Office inference settings differ from the frozen plan")
    if (c_cfg["generation_samples"], c_cfg["ddim_steps"], c_cfg["retrieval_repeats"]) != (96,50,20):
        raise AssertionError("CIFAR inference settings differ from the frozen plan")
    if cap_cfg["steps"] != 50000 or cap_cfg["effective_diffusion_observations"] != 64:
        raise AssertionError("Capacity control is not the matched 50k/effective64 run")
    if read(CAPACITY / "training_complete.json")["steps"] != 50000:
        raise AssertionError("Capacity training incomplete")
    final_checkpoint = CAPACITY / "checkpoints/step50000.pt"
    state = torch.load(final_checkpoint, map_location="cpu", weights_only=False)
    if state["step"] != 50000 or json.loads(json.dumps(state["config"])) != cap_cfg or len(state["ema"]) != 2:
        raise AssertionError("Capacity final checkpoint metadata mismatch")
    logs = [json.loads(s) for s in (CAPACITY / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    expected_steps = [1] + list(range(50,50001,50))
    if [r["step"] for r in logs] != expected_steps:
        raise AssertionError("Capacity training log steps missing, duplicated or nonmonotonic")
    if any(r["effective_diffusion_observations"] != 64 or not math.isfinite(r["loss"]) for r in logs):
        raise AssertionError("Capacity effective-batch or finite-loss audit failed")
    office_ret = read(OFFICE / "transported_retrieval.json")
    if len(office_ret["rows"]) != 20*4 or any(len(r["classes"]) != 10 for r in office_ret["rows"]):
        raise AssertionError("Office retrieval incomplete")
    office_gen = {}
    office_time = {}
    for which, expected in (("train",45),("test",10)):
        g = read(OFFICE / f"direct_target_{which}.json")
        t = read(OFFICE / f"timestep_{which}.json")
        if len(g["rows"]) != expected or len(t["rows"]) != expected*5:
            raise AssertionError(f"Office {which} generation/timestep incomplete")
        for r in g["rows"]:
            if r["generated_n"] != 96 or r["query_n"] != 20 or set(r["target_support_ids"]) & set(r["query_ids"]):
                raise AssertionError(f"Office {which} support/query or sample count invalid")
        office_gen[which], office_time[which] = g, t
    capacity = read(CAPACITY / "evaluation.json")
    if len(capacity["rows"]) != 45:
        raise AssertionError("Capacity evaluation incomplete")
    original_by_class = {r["class"]: r for r in office_gen["train"]["rows"]}
    for r in capacity["rows"]:
        if r["n_generated"] != 96 or r["heldout_real_ids"] != original_by_class[r["class_name"]]["query_ids"]:
            raise AssertionError("Capacity and frozen model do not share the same held-out query set")
    cifar_ret, cifar_time, cifar_gen = {}, {}, {}
    for which, expected in (("train",60),("test",20)):
        for rel in RELATIONS:
            key = which, rel
            ret = read(CIFAR / f"retrieval_{which}_{rel}.json")
            tim = read(CIFAR / f"timestep_{which}_{rel}.json")
            gen = read(CIFAR / f"direct_target_{which}_{rel}.json")
            if len(ret["rows"]) != 20*4 or len(tim["rows"]) != expected*5 or len(gen["rows"]) != expected:
                raise AssertionError(f"CIFAR {which}/{rel} incomplete")
            for r in gen["rows"]:
                if r["generated_n"] != 96 or r["target_support_n"] != 200 or r["target_query_n"] != 50:
                    raise AssertionError("CIFAR sample/support/query count mismatch")
                if set(r["target_support_ids"]) & set(r["target_query_ids"]):
                    raise AssertionError("CIFAR target support/query overlap")
            cifar_ret[key], cifar_time[key], cifar_gen[key] = ret, tim, gen
    return office_ret, office_time, office_gen, capacity, cifar_ret, cifar_time, cifar_gen


def main():
    office_ret, office_time, office_gen, capacity, cifar_ret, cifar_time, cifar_gen = audit()
    lines = ["# CIFAR and Office-Home diagnostic experiments",
             "", "This report covers only the experimental priorities 3–7 of the supplied plan. "
             "GMM work, new benchmarks, paper edits, and headline-suite replacement are out of scope. "
             "All results are exploratory and use frozen Meta-Diff checkpoints except Priority 6, "
             "the explicitly requested new class-embedding capacity control.", "",
             "A positive `wrong − correct` denoising-loss difference supports the correct coordinate. "
             "Lower DINO-SW/MMD is better. Semantic identity is interpreted against the "
             "real-image evaluator ceiling; Clipart share is a separate domain indicator.", ""]
    # Office Priority 3
    lines += ["## Priority 3 — Office-Home transported-coordinate retrieval", "",
              "Ten held-out classes, 20 fixed support resamples, 16 Product source images and up to "
              "32 disjoint Clipart target-support images per class. Retrieval candidates are the "
              "ten target-class coordinates.", "",
              "| Query route | L2 Top-1 | Cosine Top-1 | L2 nearest-wrong minus correct | Cosine correct minus nearest-wrong |",
              "|---|---:|---:|---:|---:|"]
    for route in ("source_direct","correct_transport","wrong_source_transport","relation_only"):
        v = office_ret["summary"][route]
        lines.append(f"| {route} | {pct(v['top1_l2']['mean'])} | {pct(v['top1_cosine']['mean'])} | "
                     f"{v['l2_margin_other_minus_same']['mean']:+.5f} | "
                     f"{v['cosine_margin_same_minus_other']['mean']:+.5f} |")
    classes = office_ret["rows"][0]["classes"]
    per_route = {}
    for route in ("source_direct","correct_transport","wrong_source_transport"):
        rr = [r for r in office_ret["rows"] if r["route"] == route]
        per_route[route] = np.asarray([np.mean([r["l2_correct"][i] for r in rr]) for i in range(len(classes))])
    for route in ("source_direct","wrong_source_transport"):
        delta = ci(per_route["correct_transport"]-per_route[route])
        lines.append(f"Correct transport minus {route} L2 Top-1, class-cluster bootstrap: "
                     f"{interval(delta, True)}.")
    lines += ["", "The relation-only coordinate is identical for every class; its Top-1 "
              "is a tie-breaking/chance control, not task retrieval.", ""]
    # Office Priority 4
    lines += ["## Priority 4 — Office-Home seen versus unseen direct target-coordinate generation", "",
              "Each class uses all available Clipart support outside 20 fixed query images. "
              "The frozen EMA generator draws 96 samples with 50-step DDIM from direct `z_T`; "
              "transport is bypassed. `Train` denotes classes seen by the original Meta-Diff "
              "training, not images held out from it.", "",
              "| Class group | Classes | Generated identity | Real-query identity | DINO-SW ↓ | DINO-MMD ↓ | Clipart share |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for which in ("train","test"):
        s = office_gen[which]["summary"]
        lines.append(f"| {which} | {len(office_gen[which]['rows'])} | {pct(s['semantic_fraction']['mean'])} | "
                     f"{pct(s['real_semantic_fraction']['mean'])} | {s['sw']['mean']:.5f} | "
                     f"{s['mmd']['mean']:.5f} | {pct(s['clipart_share']['mean'])} |")
    seen = office_gen["train"]["rows"]; unseen = office_gen["test"]["rows"]
    unseen_minus_seen = independent_difference(
        [r["semantic_fraction"] for r in unseen],
        [r["semantic_fraction"] for r in seen])
    lines.append("Unseen minus seen generated identity, independent class bootstrap: "
                 f"{interval(unseen_minus_seen, True)}. "
                 "This is descriptive, not a paired causal estimate because the class sets differ.")
    lines += ["", "## Priority 5 — Office-Home coordinate usefulness across diffusion time", "",
              "Real Clipart queries, direct target coordinates, a cyclic wrong-class target coordinate, "
              "identical `(x_t, epsilon, t)` in each pair. Five equal 200-step bins; "
              "95% intervals resample classes.", "",
              "| Timesteps | Train: wrong − correct ε-MSE | Held-out: wrong − correct ε-MSE |",
              "|---|---:|---:|"]
    for b in range(5):
        a = office_time["train"]["summary"][str(b)]["delta_wrong_minus_correct"]
        z = office_time["test"]["summary"][str(b)]["delta_wrong_minus_correct"]
        f = lambda q: f"{q['mean']:+.6f} [{q['ci95'][0]:+.6f}, {q['ci95'][1]:+.6f}]"
        lines.append(f"| {200*b}–{200*b+199} | {f(a)} | {f(z)} |")
    # Office Priority 6
    lines += ["", "## Priority 6 — Explicit class-conditioning capacity control", "",
              "A newly initialized but otherwise matched 64px FiLM U-Net was trained for 50,000 "
              "updates with a learned 16-dimensional embedding for each of the 45 training "
              "Clipart classes. The set encoder and transport were not used. Its two 32-image "
              "microbatches yield 64 independently noised observations/update. Evaluation uses "
              "the same 20 query-image IDs/class, 96 samples/class and 50-step DDIM as Priority 4.", "",
              "| Route on 45 seen classes | Generated identity | Real-query identity | DINO-SW ↓ | DINO-MMD ↓ | Clipart share |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, s in (("Original direct `z_T`",office_gen["train"]["summary"]),
                    ("Explicit class embedding",capacity["summary"])):
        lines.append(f"| {name} | {pct(s['semantic_fraction']['mean'])} | "
                     f"{pct(s['real_semantic_fraction']['mean'])} | {s['sw']['mean']:.5f} | "
                     f"{s['mmd']['mean']:.5f} | {pct(s['clipart_share']['mean'])} |")
    by_class = {r["class"]:r for r in seen}
    pairs = [(by_class[r["class_name"]],r) for r in capacity["rows"]]
    lines.append("Explicit embedding minus original direct `z_T`, paired by class: identity "
                 f"{interval(ci([b['semantic_fraction']-a['semantic_fraction'] for a,b in pairs]),True)}; "
                 f"DINO-SW reduction {interval(ci([a['sw']-b['sw'] for a,b in pairs]))}.")
    lines.append("The explicit embedding improves identity but still reaches only 6.90% "
                 "against 50.33% on the corresponding real queries. It therefore does not "
                 "establish reliable semantic-class generation by the matched backbone/FiLM "
                 "training regime. The plan's prerequisite for the contingent rank-loss "
                 "intervention is not met; no rank-loss run is launched.")
    lines += ["", "This is a capacity diagnostic, not a Meta-Diff baseline or a zero-shot result. "
              "The original model may have trained on the train-class query images; the "
              "capacity control explicitly held them out.", ""]
    # CIFAR Priority 7
    lines += ["## Priority 7 — Matching CIFAR diagnostics", "",
              "Frozen 50k EMA FiLM + linear-transport checkpoint; all three original corruption "
              "relations; 60 seen and 20 unseen fine classes. Direct `z_T` uses 200 target "
              "support images after an explicit post-hoc repartition and 50 disjoint target "
              "queries. A single frozen DINO nearest-prototype evaluator uses 20 clean source "
              "images/class and ranks all 80 classes, so real-query accuracy is reported as "
              "instrument calibration. This is not the headline CIFAR protocol.", "",
              "### Transported-coordinate retrieval", "",
              "Twenty source/target 64-image support resamples per class and relation; candidate "
              "coordinates are within each seen or unseen group. Retrieval intervals in raw JSON "
              "describe support-resample variability, not independent task replication.", "",
              "| Group | Relation | Query route | L2 Top-1 | Cosine Top-1 | L2 margin | Cosine margin |",
              "|---|---|---|---:|---:|---:|---:|"]
    for which in ("train","test"):
        for rel in RELATIONS:
            s = cifar_ret[(which,rel)]["summary"]
            for route in ("source_direct","correct_transport","wrong_source_transport","relation_only"):
                v = s[route]
                lines.append(f"| {which} | {rel} | {route} | {pct(v['top1_l2']['mean'])} | "
                             f"{pct(v['top1_cosine']['mean'])} | "
                             f"{v['l2_margin_other_minus_same']['mean']:+.5f} | "
                             f"{v['cosine_margin_same_minus_other']['mean']:+.5f} |")
    lines.append("Relation-only is a class-constant query coordinate; its Top-1 rate is "
                 "determined by ties/which target happens to be nearest, not by source identity.")
    lines += ["", "Paired L2 Top-1 contrasts across the 20 fixed support resamples "
              "(descriptive resample intervals, not class-cluster inference):", "",
              "| Group | Relation | Correct − raw source | Correct − wrong source |",
              "|---|---|---:|---:|"]
    for which in ("train","test"):
        for rel in RELATIONS:
            rr = {(r["repeat"],r["route"]):r for r in cifar_ret[(which,rel)]["rows"]}
            diffs = []
            for control in ("source_direct","wrong_source_transport"):
                diffs.append(ci([rr[(rep,"correct_transport")]["top1_l2"]-
                                 rr[(rep,control)]["top1_l2"] for rep in range(20)]))
            lines.append(f"| {which} | {rel} | {interval(diffs[0],True)} | {interval(diffs[1],True)} |")
    lines += ["", "### Direct target-coordinate generation", "",
              "| Group | Relation | Generated identity | Real-query identity | DINO-SW ↓ | DINO-MMD ↓ |",
              "|---|---|---:|---:|---:|---:|"]
    for which in ("train","test"):
        for rel in RELATIONS:
            s = cifar_gen[(which,rel)]["summary"]
            lines.append(f"| {which} | {rel} | {pct(s['semantic_fraction']['mean'])} | "
                         f"{pct(s['real_semantic_fraction']['mean'])} | {s['sw']['mean']:.5f} | "
                         f"{s['mmd']['mean']:.5f} |")
    lines.append("Unseen minus seen generated identity, independent class bootstrap "
                 "(different class sets): " + "; ".join(
                     f"{rel} {interval(independent_difference(
                         [r['semantic_fraction'] for r in cifar_gen[('test',rel)]['rows']],
                         [r['semantic_fraction'] for r in cifar_gen[('train',rel)]['rows']]),True)}"
                     for rel in RELATIONS) + ".")
    lines += ["", "### Timestep-binned correct-versus-wrong coordinate advantage", "",
              "Class-bootstrap mean and 95% interval for wrong-minus-correct ε-MSE. "
              "The same target query, noise and timestep are used in each pair.", "",
              "| Group | Relation | 0–199 | 200–399 | 400–599 | 600–799 | 800–999 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for which in ("train","test"):
        for rel in RELATIONS:
            s = cifar_time[(which,rel)]["summary"]
            vals = []
            for b in range(5):
                q = s[str(b)]["delta_wrong_minus_correct"]
                vals.append(f"{q['mean']:+.5f} [{q['ci95'][0]:+.5f},{q['ci95'][1]:+.5f}]")
            lines.append(f"| {which} | {rel} | " + " | ".join(vals) + " |")
    lines += ["", "## Interpretation boundary", "",
              "The explicit class control determines whether the unchanged backbone/FiLM path "
              "can express semantic identity when the coordinate is learned directly. "
              "Transported retrieval localizes coordinate alignment; direct `z_T` bypasses "
              "transport; and the time-bin probe measures whether the denoiser uses the "
              "coordinate at different noise levels. None of these diagnostics alone proves "
              "that the U-Net architecture itself is the unique cause of any identity failure.", "",
              "The rank-loss intervention remains contingent on both a successful explicit "
              "class-capacity control and evidence that the ordinary denoising objective "
              "underuses task-discriminative information in `z`; it has not been run by this report.", "",
              "## Traceability", "",
              f"- Office raw diagnostics: `{OFFICE.relative_to(REPO)}`",
              f"- Office class-capacity control: `{CAPACITY.relative_to(REPO)}`",
              f"- CIFAR raw diagnostics: `{CIFAR.relative_to(REPO)}`",
              "- The report builder checks full class/relation counts, 20 retrieval resamples, "
              "five time bins, 96 generated samples, checkpoint/manifest hashes, the full "
              "50,000-step capacity checkpoint and effective-batch logs, and target "
              "support/query disjointness before writing this file.", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    audit_record = {"status":"PASS", "report":str(OUT),
                    "office_priorities":[3,4,5,6], "cifar_priorities":[7],
                    "office_retrieval_resamples":20, "office_train_classes":45,
                    "office_test_classes":10, "cifar_train_classes":60,
                    "cifar_test_classes":20, "cifar_relations":list(RELATIONS),
                    "generation_samples_per_class":96, "ddim_steps":50,
                    "capacity_steps":50000, "capacity_logged_rows":1001,
                    "capacity_effective_diffusion_observations":64,
                    "hashes_checked":True, "target_support_query_disjoint_checked":True}
    (OUT.parent / "final_audit.json").write_text(json.dumps(audit_record,indent=2),encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()

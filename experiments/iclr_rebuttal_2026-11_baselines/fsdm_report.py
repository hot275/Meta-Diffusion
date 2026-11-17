"""Writes FSDM_RESULTS.md from work/fsdm/fsdm_test_summary.json, work/fsdm/fsdm_test_rows.jsonl,
work/fsdm/fsdm_frozen_ckpt.json, work/fsdm/fsdm_val_rows.jsonl and work/fsdm/train_log.jsonl.

Numbers only, generated from the files. One standard for every row: the paired mean with its
class-cluster 95% bootstrap interval (20 test classes, 10,000 resamples, seed 20261020), as
fsdm_cifar.summarise computes it. Every check is an assertion that raises.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W = HERE / "work" / "fsdm"


def jl(p: Path) -> list[dict]:
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


S = json.loads((W / "fsdm_test_summary.json").read_text(encoding="utf-8"))
ROWS = jl(W / "fsdm_test_rows.jsonl")
FZ = json.loads((W / "fsdm_frozen_ckpt.json").read_text(encoding="utf-8"))
VAL = jl(W / "fsdm_val_rows.jsonl")
TL = jl(W / "train_log.jsonl")
KS = ("K=1", "K=5", "K=20", "K=pooled")
METRICS = (("sw", "pixel SW (lower is better)"), ("mmd", "energy MMD (lower is better)"),
           ("dino", "DINO requested-class fraction (higher is better)"),
           ("cnn", "CNN class consistency (higher is better)"))

# ---- checks (raise) -------------------------------------------------------------------------
fs = [r for r in ROWS if r["route"] == "fsdm"]
tr = [r for r in ROWS if r["route"] == "transport"]
assert len(ROWS) == 360 and len(fs) == 180 and len(tr) == 180, (len(ROWS), len(fs), len(tr))
assert len({(r["episode"], r["route"]) for r in ROWS}) == 360, "duplicate (episode, route) rows"
assert {r["episode"] for r in fs} == {r["episode"] for r in tr} == set(range(180))
for k in (1, 5, 20):
    assert sum(r["k"] == k for r in fs) == 60, k
assert len({r["fid"] for r in ROWS}) == 20
assert all(r["ckpt_step"] == FZ["chosen_step"] for r in fs), "a row from another checkpoint"
assert all(r["target_images_used"] == r["k"] for r in fs)
assert all(r["target_images_used"] == 0 and r["trainable_params_at_test"] == 0 for r in tr)
assert max(r["archived_sw_gap"] for r in tr) < 1e-5
assert all(r["n_generated"] == 96 for r in ROWS)
n_params = {r["fsdm_params"] for r in fs}
assert len(n_params) == 1
n_params = n_params.pop()
steps = [r["step"] for r in TL]
assert all(b > a for a, b in zip(steps, steps[1:])) and steps[-1] == 100_000, steps[-1]
assert {r["micro_sets"] for r in TL} == {4}, "chunk size changed during training"
cands = tuple(FZ["candidates"])
assert cands == (60_000, 70_000, 80_000, 90_000, 100_000), cands
for s in cands:
    assert sum(r["ckpt_step"] == s for r in VAL) == FZ["n_val_episodes"] == 12, s
    assert abs(np.mean([r["sw"] for r in VAL if r["ckpt_step"] == s]) - FZ["mean_val_pixel_sw"][str(s)]) < 1e-12
assert FZ["chosen_step"] == min(cands, key=lambda s: (FZ["mean_val_pixel_sw"][str(s)], s))
CDM = json.loads((HERE / "work" / "cdm_test_summary.json").read_text(encoding="utf-8"))
for k in KS:                    # transport is the same 180 episodes, regenerated in another run
    for m in ("sw", "mmd", "dino"):
        a, b = S["means"][f"transport|{k}|{m}"]["mean"], CDM["means"][f"transport|{k}|{m}"]["mean"]
        assert abs(a - b) < 1e-9, (k, m, a, b)
CNN_GAP = max(abs(S["means"][f"transport|{k}|cnn"]["mean"] - CDM["means"][f"transport|{k}|cnn"]["mean"]) for k in KS)
fifth = [r["train_loss"] for r in TL if r["step"] > 80_000]
probe = [(r["step"], r["probe_mse_ema"]) for r in TL if "probe_mse_ema" in r]


def cell(c, signed=False):
    if c is None:
        return "–"
    f = "{:+.4f}" if signed else "{:.4f}"
    return f"{f.format(c['mean'])} [{f.format(c['lo'])}, {f.format(c['hi'])}]"


L = ["# Official FSDM on CIFAR-100: test results", "",
     "Official FSDM (Giannone, Nielsen and Winther, 2022): the authors' repository "
     "georgosgeorgos/few-shot-diffusion-models at commit 8bba697, imported unmodified, configuration "
     "`vfsddpm_cifar100_vit_film_mean_sigma`, **trained here on this paper's 60 training classes** (the "
     "published weights are not used, and the paper's FC100 split is not the split used here). Driver: "
     "`fsdm_cifar.py`; the deviations from the repository are listed in `STATUS.md`, section 2.", "",
     "## What was run", "",
     f"- **Architecture.** VFSDDPM: a ViT set encoder (patch 8, width 256, depth 6, 12 heads, mean pooling, "
     "deterministic context of 256) conditions an improved-DDPM U-Net (64 base channels, 2 residual blocks per "
     "level, attention at 16×16 and 8×8 with 4 heads, scale-shift norm, dropout 0.2, learned variance, 1,000 "
     f"linear-schedule steps) by FiLM. {n_params / 1e6:.2f}M parameters. EMA weights (rate 0.995) are used at test.",
     f"- **Training.** {steps[-1]:,} steps reached, the official 100k; the 15 Nov 10:00 UTC fallback did not "
     "apply. AdamW, lr 1e-4, batch of 32 sets of 6 (accumulated over chunks of 4 sets), seed 0. Data: "
     "(class, domain) concepts over the 60 training classes, clean and the 3 corruptions. "
     f"Training loss over the final fifth (steps 80k–100k, {len(fifth)} logged points): mean {np.mean(fifth):.4f}; "
     "denoising MSE of the EMA weights on a fixed probe (64 validation sets of 6, fixed t and noise) "
     + ", ".join(f"{v:.4f} at {s // 1000}k" for s, v in probe if s >= 60_000) + ".",
     "- **Resolution.** 32×32, scored at 32×32 against the target query images, as Meta-Diff's Table 1B rows.",
     "- **Sampling.** The official `sample_conditional.py`: the context from the K_T support images "
     "(encoder timestep input zero), ancestral sampling on 250 respaced steps, clipped. Meta-Diff transport "
     "uses DDIM-50.",
     "- **Target-support budgets.** K_T = 1, 5 and 20 target images per episode, 60 test episodes each "
     "(the 180 Table 1B test episodes: 20 test classes × 3 corruptions × 3 K_T), 1 repeat. FSDM uses the K_T "
     "target images as its support set; it has no source images, no relation label and no test-time update. "
     "Transport uses no target image (K_T = 0 information; the K_T column only indexes the episode).",
     "- **Checkpoint chosen on validation only**, among 60k, 70k, 80k, 90k and 100k (fixed 12 Nov, before any "
     f"test result): lowest mean validation pixel SW at K_T = {FZ['K_T']} on the first {FZ['val_classes']} "
     f"validation classes × 3 corruptions ({FZ['n_val_episodes']} episodes), 96 samples each.", "",
     "| Checkpoint | Mean validation pixel SW (12 episodes) |", "|---|---|"]
for s in cands:
    mark = " (chosen)" if s == FZ["chosen_step"] else ""
    L.append(f"| {s:,}{mark} | {FZ['mean_val_pixel_sw'][str(s)]:.4f} |")
gs = {r: S["means"].get(f"{r}|K=pooled|generation_seconds") for r in ("transport", "fsdm")}
L += ["",
      f"Generated by `fsdm_report.py` from `work/fsdm/fsdm_test_summary.json` (rows: "
      f"`work/fsdm/fsdm_test_rows.jsonl`, {len(ROWS)} rows = 180 episodes × 2 routes, 1 repeat). Meta-Diff "
      "transport uses the headline checkpoint `cifar_ds3_step50000.pt` (50,000 meta-training steps), is "
      "regenerated in the same run with the same noise seed (4321 + 100 i) and scored by the same instrument "
      f"instances, and reproduces the archived Table 1B SW (maximum gap {max(r['archived_sw_gap'] for r in tr):.1e} "
      f"over {len(tr)} episodes). 96 samples per episode for both routes. Mean generation time per episode "
      f"(shared GPU): transport {cell(gs['transport'])} s, FSDM {cell(gs['fsdm'])} s.", "",
      "**Reading the tables.** Means: mean over the 20 test classes of the per-class mean, with its "
      "class-cluster 95% bootstrap interval. Paired rows: FSDM − transport for SW and MMD, transport − FSDM "
      "for DINO and CNN, so **positive favours transport** (which uses no target image). Every interval uses "
      "the same standard; no row is marked as significant.", ""]
for m, name in METRICS:
    L += [f"## {name}", "", "| Route | " + " | ".join(KS) + " |", "|---|" + "---|" * len(KS)]
    for route in ("transport", "fsdm"):
        L.append(f"| {route} | " + " | ".join(cell(S["means"].get(f"{route}|{k}|{m}")) for k in KS) + " |")
    L.append("| **FSDM vs transport (paired)** | "
             + " | ".join(cell(S["paired"].get(f"fsdm vs transport|{k}|{m}"), True) for k in KS) + " |")
    L.append("")
L += ["Real target images under the same instruments: DINO "
      f"{cell(S['means'].get('transport|K=pooled|real_dino'))}, CNN {cell(S['means'].get('transport|K=pooled|real_cnn'))}.", "",
      "Transport's SW, MMD and DINO means equal those of the CDM-style run (`CDM_RESULTS.md`, the same 180 "
      "episodes) to 1e-9 (asserted). The CNN instrument is retrained in each run (8 epochs, seed 4321), and "
      f"transport's CNN means differ from that run's by at most {CNN_GAP:.4f}; within this run both routes are "
      "scored by the same instance.", ""]
(HERE / "FSDM_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
print("wrote FSDM_RESULTS.md")

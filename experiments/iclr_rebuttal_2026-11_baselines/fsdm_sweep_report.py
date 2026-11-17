"""Writes FSDM_STEP_SWEEP_RESULTS.md from work/fsdm/fsdm_test_summary_sweep.json and
work/fsdm/fsdm_test_rows_sweep.jsonl (fsdm_cifar_sweep.py).

Numbers only, generated from the files. One standard for every cell: the mean over the 20 test
classes of the per-class mean, with its class-cluster 95% bootstrap interval (10,000 resamples,
seed 20261020). Every check is an assertion that raises.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE / "work" / "fsdm"
OUT_MD = HERE / "FSDM_STEP_SWEEP_RESULTS.md"


def jl(p: Path) -> list[dict]:
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


S = json.loads((W / "fsdm_test_summary_sweep.json").read_text(encoding="utf-8"))
ROWS = jl(W / "fsdm_test_rows_sweep.jsonl")
STEPS = (100, 500, 1000)
LADDER = (50, 100, 250, 500, 1000)
ROUTE = {n: f"fsdm_s{n}_ck080000" for n in LADDER}

# ---- checks (raise) -------------------------------------------------------------------------
routes = ("transport",) + tuple(ROUTE[n] for n in STEPS)
assert len(ROWS) == 240, len(ROWS)
assert len({(r["episode"], r["route"]) for r in ROWS}) == 240, "duplicate (episode, route) rows"
assert {r["route"] for r in ROWS} == set(routes)
eps = {r["episode"] for r in ROWS}
assert len(eps) == 60 and all(r["k"] == 1 for r in ROWS)
for route in routes:
    assert {r["episode"] for r in ROWS if r["route"] == route} == eps, route
assert len({r["fid"] for r in ROWS}) == 20 and len({r["cor"] for r in ROWS}) == 3
for r in ROWS:
    assert r["seed"] == 4321 + 100 * r["episode"] and r["n_generated"] == 96, r["episode"]
tr = [r for r in ROWS if r["route"] == "transport"]
assert all(r["target_images_used"] == 0 and r["trainable_params_at_test"] == 0 and r["sampler"] == "DDIM-50" for r in tr)
assert max(r["archived_sw_gap"] for r in tr) < 1e-5
for n in STEPS:
    rr = [r for r in ROWS if r["route"] == ROUTE[n]]
    assert all(r["n_steps"] == n and r["ckpt_step"] == 80_000 and r["target_images_used"] == 1
               and r["sampler"].startswith(f"ancestral, {n} respaced steps") for r in rr), n
    assert {r["fsdm_params"] for r in rr} == {29_651_846}, n
assert set(S["routes"]) == {ROUTE[n] for n in LADDER}
for n in LADDER:
    assert S["routes"][ROUTE[n]]["n_steps"] == n and S["routes"][ROUTE[n]]["ckpt_step"] == 80_000
    for m in ("sw", "mmd", "dino", "generation_seconds"):
        assert f"{ROUTE[n]}|{m}" in S["means"], (n, m)
        if m != "generation_seconds":
            assert f"{ROUTE[n]}|{m}" in S["paired_vs_transport"], (n, m)
for a, b in zip(LADDER[:-1], LADDER[1:]):
    for m in ("sw", "mmd", "dino"):
        assert f"{b} vs {a}|{m}" in S["paired_vs_previous"], (a, b, m)


def cell(c, signed=False, digits=4):
    if c is None:
        return "–"
    f = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"{f.format(c['mean'])} [{f.format(c['lo'])}, {f.format(c['hi'])}]"


def src(n):
    return "this run" if n in STEPS else ("`fsdm_test_rows_steps50.jsonl`" if n == 50 else "`fsdm_test_rows.jsonl` (primary)")


L = ["# Official FSDM on CIFAR-100: sampling-step sweep at K_T = 1", "",
     "Added on 15 Nov: does the result keep "
     "improving as the number of sampling steps grows? It belongs to the comparison of zero-target Meta-Diff "
     "transport with FSDM given one target image. The runs were fixed before any result and are reported whatever "
     "their direction. Driver: `fsdm_cifar_sweep.py`, which imports `fsdm_cifar.py` unedited; the repository "
     "(commit 8bba697) is unmodified. **The primary FSDM result stays the 250-step test in `FSDM_RESULTS.md`.**", "",
     "## What was run", "",
     "- **FSDM**: the 80,000-step checkpoint (the frozen validation selection of `FSDM_RESULTS.md`), EMA weights, the "
     "official ancestral sampler (`p_sample_loop`, clipped) on 100, 500 and 1000 respaced steps "
     "(`timestep_respacing` \"100\", \"500\", \"1000\"; 1000 keeps every timestep, the official default chain; "
     "asserted). The support set is the episode's one target image.",
     "- **50 and 250 steps were not rerun.** Their rows are the K_T = 1 rows of the 50-step run "
     "(`fsdm_test_rows_steps50.jsonl`, run A) and of the primary 250-step test (`fsdm_test_rows.jsonl`): the same "
     "checkpoint, episodes and noise seeds, scored by the same pixel SW, energy MMD and DINO instruments (the "
     "summary asserts that their transport rows match this run's to 1e-6 on every episode). The CNN instrument is "
     "retrained in each run, so their CNN cells are left out.",
     f"- **Episodes**: the {len(eps)} Table 1B test episodes with K_T = 1 (20 test classes × 3 corruptions), 1 repeat, "
     "96 samples per episode, noise seed 4321 + 100 i (i the index in the 180-episode list; every step count uses "
     "the same seed), 32×32.",
     f"- **Transport**: Meta-Diff transport (checkpoint `cifar_ds3_step50000.pt`, DDIM-50, no target image), "
     f"regenerated once per episode; it reproduces the archived Table 1B SW (maximum gap "
     f"{max(r['archived_sw_gap'] for r in tr):.1e} over {len(tr)} episodes).", "",
     f"Generated by `fsdm_sweep_report.py` from `work/fsdm/fsdm_test_summary_sweep.json` (rows: "
     f"`work/fsdm/fsdm_test_rows_sweep.jsonl`, {len(ROWS)} rows = 60 episodes × 4 routes). Every cell: mean over "
     "the 20 test classes of the per-class mean, with its class-cluster 95% bootstrap interval. No row is marked "
     "as significant.", "",
     "## Means", "",
     "Lower is better for SW and MMD; higher is better for DINO (requested-class fraction) and CNN (class consistency).", "",
     "| Route | Rows from | Pixel SW | Energy MMD | DINO | CNN | Generation s / episode |",
     "|---|---|---|---|---|---|---|",
     "| transport (DDIM-50, no target image) | this run | " + " | ".join(
         cell(S["means"].get(f"transport|{m}"), digits=(2 if m == "generation_seconds" else 4))
         for m in ("sw", "mmd", "dino", "cnn", "generation_seconds")) + " |"]
for n in LADDER:
    L.append(f"| FSDM, {n} steps | {src(n)} | " + " | ".join(
        cell(S["means"].get(f"{ROUTE[n]}|{m}"), digits=(2 if m == "generation_seconds" else 4))
        for m in ("sw", "mmd", "dino", "cnn", "generation_seconds")) + " |")
L += ["", "Generation seconds are wall-clock on a GPU shared with other jobs, timed in different runs for the 50- and "
      "250-step rows; they are not a controlled timing.", "",
      f"Real target images under the same instruments: DINO {cell(S['means'].get('transport|real_dino'))}, "
      f"CNN {cell(S['means'].get('transport|real_cnn'))}.", "",
      "## FSDM paired with transport, per episode", "",
      "FSDM − transport for SW and MMD, transport − FSDM for DINO and CNN: **positive favours transport**, which "
      "uses no target image.", "",
      "| Steps | Pixel SW | Energy MMD | DINO | CNN |", "|---|---|---|---|---|"]
for n in LADDER:
    L.append(f"| {n} | " + " | ".join(cell(S["paired_vs_transport"].get(f"{ROUTE[n]}|{m}"), True)
                                     for m in ("sw", "mmd", "dino", "cnn")) + " |")
L += ["", "## Each step count paired with the previous one, per episode", "",
      "(N steps) − (previous step count) for every metric, so a **negative** SW or MMD cell and a **positive** DINO "
      "or CNN cell mean the larger step count scored better.", "",
      "| Steps | Pixel SW | Energy MMD | DINO | CNN |", "|---|---|---|---|---|"]
for a, b in zip(LADDER[:-1], LADDER[1:]):
    L.append(f"| {b} vs {a} | " + " | ".join(cell(S["paired_vs_previous"].get(f"{b} vs {a}|{m}"), True)
                                           for m in ("sw", "mmd", "dino", "cnn")) + " |")
L.append("")
OUT_MD.write_text("\n".join(L), encoding="utf-8")
print(f"wrote {OUT_MD.name}")

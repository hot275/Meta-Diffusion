"""Writes FSDM_STEPS50_RESULTS.md from work/fsdm/fsdm_test_summary_steps50.json and
work/fsdm/fsdm_test_rows_steps50.jsonl (fsdm_cifar_steps.py), with the 250-step summary
(work/fsdm/fsdm_test_summary.json, read only) as a labelled reference line.

Numbers only, generated from the files. One standard for every row: the paired mean with its
class-cluster 95% bootstrap interval (20 test classes, 10,000 resamples, seed 20261020).
Every check is an assertion that raises.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE / "work" / "fsdm"


def jl(p: Path) -> list[dict]:
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


S = json.loads((W / "fsdm_test_summary_steps50.json").read_text(encoding="utf-8"))
ROWS = jl(W / "fsdm_test_rows_steps50.jsonl")
R250 = json.loads((W / "fsdm_test_summary.json").read_text(encoding="utf-8"))
KS = ("K=1", "K=5", "K=20", "K=pooled")
ARMS = (("fsdm_s50_ck080000", "A", 80_000, True), ("fsdm_s50_ck050000", "C", 50_000, False))
METRICS = (("sw", "pixel SW (lower is better)"), ("mmd", "energy MMD (lower is better)"),
           ("dino", "DINO requested-class fraction (higher is better)"),
           ("cnn", "CNN class consistency (higher is better)"))

# ---- checks (raise) -------------------------------------------------------------------------
routes = ("transport",) + tuple(a[0] for a in ARMS)
assert len(ROWS) == 540, len(ROWS)
assert len({(r["episode"], r["route"]) for r in ROWS}) == 540, "duplicate (episode, route) rows"
assert {r["route"] for r in ROWS} == set(routes)
for route in routes:
    rr = [r for r in ROWS if r["route"] == route]
    assert {r["episode"] for r in rr} == set(range(180)), route
    for k in (1, 5, 20):
        assert sum(r["k"] == k for r in rr) == 60, (route, k)
assert len({r["fid"] for r in ROWS}) == 20
seed = {}
for r in ROWS:
    assert seed.setdefault(r["episode"], r["seed"]) == r["seed"], "routes of one episode with different seeds"
    assert r["n_generated"] == 96
tr = [r for r in ROWS if r["route"] == "transport"]
assert all(r["target_images_used"] == 0 and r["trainable_params_at_test"] == 0 and r["sampler"] == "DDIM-50" for r in tr)
assert max(r["archived_sw_gap"] for r in tr) < 1e-5
n_params = set()
for route, arm, step, sel in ARMS:
    rr = [r for r in ROWS if r["route"] == route]
    assert all(r["ckpt_step"] == step and r["arm"] == arm and r["selected_on_validation"] is sel for r in rr), route
    assert all(r["sampler"] == "ancestral, 50 respaced steps" and r["target_images_used"] == r["k"] for r in rr), route
    n_params |= {r["fsdm_params"] for r in rr}
assert n_params == {29_651_846}, n_params
for k in KS:                   # the same 180 episodes scored in the 250-step run (deterministic instruments)
    for m in ("sw", "mmd", "dino"):
        a, b = S["means"][f"transport|{k}|{m}"]["mean"], R250["means"][f"transport|{k}|{m}"]["mean"]
        assert abs(a - b) < 1e-9, (k, m, a, b)
CNN_GAP = max(abs(S["means"][f"transport|{k}|cnn"]["mean"] - R250["means"][f"transport|{k}|cnn"]["mean"]) for k in KS)


def cell(c, signed=False):
    if c is None:
        return "–"
    f = "{:+.4f}" if signed else "{:.4f}"
    return f"{f.format(c['mean'])} [{f.format(c['lo'])}, {f.format(c['hi'])}]"


L = ["# Official FSDM on CIFAR-100 at 50 sampling steps: added rows", "",
     "Added on 15 Nov so that FSDM can be "
     "compared with Meta-Diff transport (DDIM-50) at equal sampling steps. **The primary FSDM result stays the "
     "250-step official configuration in `FSDM_RESULTS.md`**; these rows are added to it. The runs were fixed "
     "before any result and are reported whatever their direction. Driver: `fsdm_cifar_steps.py`, which imports "
     "`fsdm_cifar.py` unedited; the repository (commit 8bba697) is unmodified.", "",
     "## What was run", "",
     "- **A, `fsdm_s50_ck080000`.** The 80,000-step checkpoint, i.e. the frozen validation selection of "
     "`FSDM_RESULTS.md`, EMA weights. The official ancestral sampler (`p_sample_loop`, clipped) on 50 respaced "
     "steps (`timestep_respacing` \"50\", timesteps 0 to 999 evenly spaced; asserted).",
     "- **C, `fsdm_s50_ck050000`.** The 50,000-step checkpoint with the same sampler. This is a row at Meta-Diff's "
     "50,000 meta-training updates, **not a selected model**: the validation candidates were 60k–100k.",
     "- **B, deterministic DDIM-50 at 80k, was not run.** The repository's `GaussianDiffusion.ddim_sample_loop` has "
     "no context argument and its loop calls `ddim_sample` without one, so the support-set context cannot reach the "
     "network: the official `sample_conditional.py` with `use_ddim=True` raises on the keyword `c`, and passing the "
     "context through `model_kwargs` collides with the positional `c=None`. Running it would need a patched "
     "repository or a re-written loop, which the request excluded. `fsdm_cifar_steps.py --mode check` asserts the "
     "missing argument.",
     f"- **Everything else as the 250-step test.** {n_params.pop() / 1e6:.2f}M parameters. The 180 Table 1B test "
     "episodes (20 test classes × 3 corruptions × K_T = 1, 5, 20; 60 per K_T), 1 repeat, 96 samples per episode, "
     "noise seed 4321 + 100 i for every route (A and C share their noise), 32×32. FSDM uses the K_T target images "
     "as its support set; transport uses no target image. Meta-Diff transport (checkpoint `cifar_ds3_step50000.pt`, "
     f"DDIM-50) is regenerated once per episode and reproduces the archived Table 1B SW (maximum gap "
     f"{max(r['archived_sw_gap'] for r in tr):.1e} over {len(tr)} episodes).", "",
     f"Generated by `fsdm_steps_report.py` from `work/fsdm/fsdm_test_summary_steps50.json` (rows: "
     f"`work/fsdm/fsdm_test_rows_steps50.jsonl`, {len(ROWS)} rows = 180 episodes × 3 routes).", "",
     "**Reading the tables.** Means: mean over the 20 test classes of the per-class mean, with its class-cluster 95% "
     "bootstrap interval. Paired rows: FSDM − transport for SW and MMD, transport − FSDM for DINO and CNN, so "
     "**positive favours transport** (which uses no target image). The row \"FSDM 250 steps, 80k\" is copied from "
     "`work/fsdm/fsdm_test_summary.json` (the primary result) for reference: the same episodes and noise seeds, "
     "scored in another run by the same SW, MMD and DINO instruments (transport's means agree to 1e-9, asserted). "
     "No row is marked as significant.", ""]
for m, name in METRICS:
    L += [f"## {name}", "", "| Route | " + " | ".join(KS) + " |", "|---|" + "---|" * len(KS)]
    L.append("| transport (DDIM-50, K_T = 0 information) | " + " | ".join(cell(S["means"].get(f"transport|{k}|{m}")) for k in KS) + " |")
    for route, arm, step, _ in ARMS:
        lab = f"FSDM 50 steps, {step // 1000}k ({arm}{', not selected' if arm == 'C' else ''})"
        L.append(f"| {lab} | " + " | ".join(cell(S["means"].get(f"{route}|{k}|{m}")) for k in KS) + " |")
    L.append("| FSDM 250 steps, 80k (primary; reference) | " + " | ".join(cell(R250["means"].get(f"fsdm|{k}|{m}")) for k in KS) + " |")
    for route, arm, step, _ in ARMS:
        L.append(f"| **{arm} vs transport (paired)** | "
                 + " | ".join(cell(S["paired"].get(f"{route} vs transport|{k}|{m}"), True) for k in KS) + " |")
    L.append("| FSDM 250 steps vs transport (paired; primary) | "
             + " | ".join(cell(R250["paired"].get(f"fsdm vs transport|{k}|{m}"), True) for k in KS) + " |")
    L.append("")
L += ["## Generation time per episode (seconds, 96 samples, shared GPU)", "",
      "| Route | " + " | ".join(KS) + " |", "|---|" + "---|" * len(KS)]
for route, lab in (("transport", "transport (DDIM-50)"), ("fsdm_s50_ck080000", "FSDM 50 steps, 80k (A)"),
                   ("fsdm_s50_ck050000", "FSDM 50 steps, 50k (C)")):
    L.append(f"| {lab} | " + " | ".join(cell(S["means"].get(f"{route}|{k}|generation_seconds")) for k in KS) + " |")
L.append("| FSDM 250 steps, 80k (primary run) | "
         + " | ".join(cell(R250["means"].get(f"fsdm|{k}|generation_seconds")) for k in KS) + " |")
L += ["",
      "Real target images under the same instruments: DINO "
      f"{cell(S['means'].get('transport|K=pooled|real_dino'))}, CNN {cell(S['means'].get('transport|K=pooled|real_cnn'))}.", "",
      "The CNN instrument is retrained in each run (8 epochs, seed 4321); transport's CNN means differ from the "
      f"250-step run's by at most {CNN_GAP:.4f}. Within this run all three routes are scored by the same instance, "
      "so the CNN row of the 250-step reference is not on the same instrument instance.", ""]
(HERE / "FSDM_STEPS50_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
print("wrote FSDM_STEPS50_RESULTS.md")

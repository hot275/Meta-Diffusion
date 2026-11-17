"""Evaluation chain for one benchmark's matched pair of runs (E3 on DomainNet, E2 on miniImageNet).

Waits for both final checkpoints, then runs, each step resumable and recorded in
experiments/GPU_JOBS.log (launched only when total GPU use is below --max-used MB):

    1. select   validation classes only: checkpoint per arm among --steps (lowest mean
                feature-space SW of the arm's zero-target route); then the target-only
                refinement budget per K_T on the chosen Meta-Diff checkpoint (and, with
                --full-ft, the full fine-tuning budget)
    2. g1       on validation, then on test, with the chosen Meta-Diff checkpoint
    3. coord    coordinate-space errors on test
    4. routes   the matched route matrix on test (--repeats episodes per class and relation)

Usage:  python run_eval_chain.py domainnet --meta domainnet_meta_film_linear_seed12345 \
            --direct domainnet_direct_film_linear_seed12345 --tag e3
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parents[1] / ".venv" / "Scripts" / "python.exe")
JOBS_LOG = HERE.parent / "GPU_JOBS.log"


def gpu_used() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def run(name: str, args: list[str], log: Path, max_used: int, gb: float, hours: float) -> None:
    while gpu_used() >= max_used:
        time.sleep(60)
    log.parent.mkdir(parents=True, exist_ok=True)
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    with log.open("a", encoding="utf-8") as f:
        p = subprocess.Popen([PY, str(HERE / "bench_eval.py")] + args, stdout=f, stderr=subprocess.STDOUT,
                             cwd=str(HERE), env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8",
                                                 "PYTHONUNBUFFERED": "1"})
        with JOBS_LOG.open("a", encoding="utf-8") as j:
            j.write(f"{stamp()} START benchmarks {name} pid={p.pid} expect=~{gb}GB ~{hours}h\n")
        rc = p.wait()
        with JOBS_LOG.open("a", encoding="utf-8") as j:
            j.write(f"{stamp()} END   benchmarks {name} pid={p.pid} rc={rc}\n")
    if rc != 0:
        raise SystemExit(f"{name} failed with rc={rc}; see {log}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--meta", required=True, help="Meta-Diff run name (checkpoint stem without _stepN)")
    ap.add_argument("--direct", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", default="30000,35000,40000,45000,50000")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--full-ft", action="store_true")
    ap.add_argument("--max-used", type=int, default=9500)  # 14 GB minus ~4.5 GB per step
    ap.add_argument("--after", default="",
                    help="';'-separated texts that must appear in GPU_JOBS.log after this chain starts "
                         "(a priority job's START line) before the first GPU step")
    a = ap.parse_args()
    work = HERE / "work" / a.dataset
    logs = work / "logs"
    final = max(int(s) for s in a.steps.split(","))
    if a.after:
        start = len(JOBS_LOG.read_text(encoding="utf-8").splitlines())
        for need in a.after.split(";"):
            while need not in "\n".join(JOBS_LOG.read_text(encoding="utf-8").splitlines()[start:]):
                time.sleep(60)
            print(time.strftime("%H:%M:%S"), "priority condition met:", need, flush=True)
        time.sleep(180)                              # let the priority job claim its memory first
    for run_name in (a.meta, a.direct):
        while not (work / "checkpoints" / f"{run_name}_step{final}.pt").exists():
            time.sleep(120)
    time.sleep(60)                                   # let the final save finish
    sel_tag = f"{a.tag}_val_select"
    sel_path = work / "select" / f"{sel_tag}.json"
    done = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}
    if not all("chosen_step" in done.get(k, {}) for k in ("meta", "direct")):
        run(f"{a.dataset}_{a.tag}_select_ckpt",
            ["select", a.dataset, "--arm", f"meta={a.meta}", "--arm", f"direct={a.direct}",
             "--steps", a.steps, "--tag", sel_tag], logs / f"{a.tag}_select.log", a.max_used, 4.5, 1)
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    meta_ck = f"{a.meta}_step{sel['meta']['chosen_step']}"
    direct_ck = f"{a.direct}_step{sel['direct']['chosen_step']}"
    budget_args = ["select", a.dataset, "--budgets", f"meta={meta_ck}", "--tag", sel_tag]
    if a.full_ft:
        budget_args += ["--ft-budgets", f"meta={meta_ck}"]
    if not (work / "select" / f"{sel_tag}_target_only_budgets.json").exists():
        run(f"{a.dataset}_{a.tag}_select_budgets", budget_args, logs / f"{a.tag}_select.log", a.max_used, 4.5, 5.5)
    for split in ("val", "test"):
        if not (work / "g1" / f"{split}_{meta_ck}.json").exists():
            run(f"{a.dataset}_{a.tag}_g1_{split}", ["g1", a.dataset, "--ckpt", meta_ck, "--split", split],
                logs / f"{a.tag}_g1.log", a.max_used, 4.5, 1)
    if not (work / "coord" / f"error_test_{meta_ck}.json").exists():
        run(f"{a.dataset}_{a.tag}_coord", ["coord", a.dataset, "--ckpt", meta_ck, "--repeats", str(a.repeats)],
            logs / f"{a.tag}_coord.log", a.max_used, 4.5, 0.5)
    routes = ["routes", a.dataset, "--arm", f"meta={meta_ck}.pt", "--arm", f"direct={direct_ck}.pt",
              "--repeats", str(a.repeats), "--tag", f"{a.tag}_test",
              "--budgets", str(work / "select" / f"{sel_tag}_target_only_budgets.json")]
    if a.full_ft:
        routes += ["--ft-budgets", str(work / "select" / f"{sel_tag}_full_ft_budgets.json")]
    run(f"{a.dataset}_{a.tag}_routes", routes, logs / f"{a.tag}_routes.log", a.max_used, 4.5, 6)
    print("chain done", meta_ck, direct_ck)


if __name__ == "__main__":
    main()

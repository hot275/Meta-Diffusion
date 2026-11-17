"""Evaluation chain for one benchmark's pair of runs (NICO++, E6, E2, E4 subsets).

Steps, each resumable (skipped when its output exists). A GPU step starts only when total GPU
use is below --max-used MiB, no coordinating-session job is waiting, no waiter of this
session with a smaller --priority number has a fresh flag, and the shared launch lock is
free; it is recorded in experiments/GPU_JOBS.log. While a step waits, and for 180 s after it
starts, the chain refreshes work/gpu_waiting/<name>.flag ("priority=<P>"); the training
launchers (launch_queue2.sh) read the same flags, so the lower number goes first. A chain
waiting for a checkpoint writes no flag (the launcher must start that training).

    1. meta final checkpoint -> select the meta checkpoint (validation classes only)
    2. --g1: G1 on val, then test, on the chosen meta checkpoint
    3. coord (GPU); with --extras, hetero and coordx (CPU, bench_extras)
    4. target-only budgets (route set full only; --full-ft adds full fine-tuning budgets)
    5. direct final checkpoint -> select the direct checkpoint
    6. routes on test (--repeats episodes per class and relation)
    7. --msweep: the generation-level source-budget sweep (bench_extras msweep)
    8. cost (CPU, bench_extras)

Usage:
    python bench_chain.py nico --meta nico_meta_film_linear_seed12345 \
        --direct nico_direct_film_linear_seed12345 --tag e5 --g1 --msweep
    python bench_chain.py domainnet --meta domainnet_meta_n40_film_linear_seed12345 \
        --direct domainnet_direct_n40_film_linear_seed12345 --tag e4_n40 --route-set e4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parents[1] / ".venv" / "Scripts" / "python.exe")
JOBS_LOG = HERE.parent / "GPU_JOBS.log"
WAITING = HERE / "work" / "gpu_waiting"


def gpu_used() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


LOCK = WAITING / "chain_launch.lock"
SETTLE = 180            # seconds a launched step keeps the lock and its flag, while it allocates
PRIORITY = 50           # set from --priority; smaller goes first


def write_flag(flag: Path) -> None:
    flag.write_text(f"{stamp()} priority={PRIORITY}\n", encoding="utf-8")


def higher_waiting(own: Path) -> bool:
    """Another fresh flag (< 180 s) with a smaller priority number: a launcher or chain step
    of this session that goes first."""
    import re
    now = time.time()
    for f in WAITING.glob("*.flag"):
        if f.name == own.name:
            continue
        try:
            if now - f.stat().st_mtime >= 180:
                continue
            m = re.search(r"priority=(\d+)", f.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError):
            continue
        if m and int(m.group(1)) < PRIORITY:
            return True
    return False


def main_waiting() -> bool:
    """A GPU job of the protocol is waiting for memory (its jobs have priority)."""
    r = subprocess.run(["bash", str(HERE / "hold_for_priority.sh")], cwd=str(HERE),
                       env={**os.environ, "HOLD_MAIN_ONLY": "1"}, capture_output=True)
    return r.returncode == 0


def acquire_lock() -> bool:
    """One chain launches at a time (several chains may run); a lock older than 15 min is stale."""
    for _ in range(2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} {stamp()}\n".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if time.time() - LOCK.stat().st_mtime > 900:
                    LOCK.unlink()
                    continue
            except FileNotFoundError:
                continue
            return False
    return False


def call(script: str, args: list[str], log: Path, name: str | None = None, max_used: int = 0,
         gb: float = 0.0, hours: float = 0.0) -> None:
    """Run one step. name given: a GPU step, gated on memory and logged in GPU_JOBS.log."""
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    flag = WAITING / f"{name}.flag"
    if name:
        WAITING.mkdir(parents=True, exist_ok=True)
        while True:
            write_flag(flag)                                         # fresh while waiting
            if not main_waiting() and not higher_waiting(flag) and acquire_lock():
                if gpu_used() < max_used:
                    break
                LOCK.unlink(missing_ok=True)
            time.sleep(60)
    print(time.strftime("%H:%M:%S"), "start", name or script, " ".join(args[:2]), flush=True)
    with log.open("a", encoding="utf-8") as f:
        p = subprocess.Popen([PY, str(HERE / script)] + args, stdout=f, stderr=subprocess.STDOUT,
                             cwd=str(HERE), env=env)
        if name:
            with JOBS_LOG.open("a", encoding="utf-8") as j:
                j.write(f"{stamp()} START benchmarks {name} pid={p.pid} expect=~{gb}GB ~{hours}h "
                        f"(GPU used {gpu_used()}MiB at launch)\n")
            t0 = time.time()
            while time.time() - t0 < SETTLE and p.poll() is None:  # keep others off while it allocates
                write_flag(flag)
                time.sleep(20)
            flag.unlink(missing_ok=True)
            LOCK.unlink(missing_ok=True)
        rc = p.wait()
        if name:
            with JOBS_LOG.open("a", encoding="utf-8") as j:
                j.write(f"{stamp()} END   benchmarks {name} pid={p.pid} rc={rc}\n")
    if rc != 0:
        raise SystemExit(f"{name or script} failed with rc={rc}; see {log}")


def wait_ckpt(path: Path) -> None:
    while not path.exists():
        time.sleep(120)
    time.sleep(60)                                    # let the final save finish


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--meta", required=True, help="Meta-Diff run name (checkpoint stem without _stepN)")
    ap.add_argument("--direct", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", default="30000,35000,40000,45000,50000")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--route-set", default="full", choices=("full", "e4"))
    ap.add_argument("--g1", action="store_true")
    ap.add_argument("--msweep", action="store_true")
    ap.add_argument("--extras", action="store_true", help="relation heterogeneity and coordinate retrieval (CPU)")
    ap.add_argument("--full-ft", action="store_true")
    ap.add_argument("--max-used", type=int, default=9500, help="14 GB minus ~4.5 GB per step")
    ap.add_argument("--priority", type=int, default=50, help="smaller goes first (see the module docstring)")
    a = ap.parse_args()
    global PRIORITY
    PRIORITY = a.priority
    ds, tag = a.dataset, a.tag
    work = HERE / "work" / ds
    logs = work / "logs"
    ck = work / "checkpoints"
    final = max(int(s) for s in a.steps.split(","))
    gate = dict(max_used=a.max_used)

    # 1. meta checkpoint
    wait_ckpt(ck / f"{a.meta}_step{final}.pt")
    sel_m = f"{tag}_val_select_meta"
    if not (work / "select" / f"{sel_m}.json").exists():
        call("bench_eval.py", ["select", ds, "--arm", f"meta={a.meta}", "--steps", a.steps, "--tag", sel_m],
             logs / f"{tag}_select.log", f"{ds}_{tag}_select_meta", gb=4.5, hours=1, **gate)
    meta_ck = f"{a.meta}_step{json.loads((work / 'select' / f'{sel_m}.json').read_text(encoding='utf-8'))['meta']['chosen_step']}"

    # 2. G1
    if a.g1:
        for split in ("val", "test"):
            if not (work / "g1" / f"{split}_{meta_ck}.json").exists():
                call("bench_eval.py", ["g1", ds, "--ckpt", meta_ck, "--split", split], logs / f"{tag}_g1.log",
                     f"{ds}_{tag}_g1_{split}", gb=3.7, hours=0.5, **gate)

    # 3. coordinates
    if not (work / "coord" / f"error_test_{meta_ck}.json").exists():
        call("bench_eval.py", ["coord", ds, "--ckpt", meta_ck, "--repeats", str(a.repeats)],
             logs / f"{tag}_coord.log", f"{ds}_{tag}_coord", gb=3.7, hours=0.3, **gate)
    if a.extras and not (work / "coord" / f"hetero_{meta_ck}.json").exists():
        call("bench_extras.py", ["hetero", ds, "--ckpt", meta_ck], logs / f"{tag}_extras.log")
    if a.extras and not (work / "coord" / f"retrieval_test_{meta_ck}.json").exists():
        call("bench_extras.py", ["coordx", ds, "--ckpt", meta_ck, "--repeats", str(a.repeats), "--device", "cpu"],
             logs / f"{tag}_extras.log")

    # 4. target-only (and full fine-tuning) budgets
    budgets = work / "select" / f"{sel_m}_target_only_budgets.json"
    ft = work / "select" / f"{sel_m}_full_ft_budgets.json"
    if a.route_set == "full" and (not budgets.exists() or (a.full_ft and not ft.exists())):
        args = ["select", ds, "--budgets", f"meta={meta_ck}", "--tag", sel_m]
        if a.full_ft:
            args += ["--ft-budgets", f"meta={meta_ck}"]
        call("bench_eval.py", args, logs / f"{tag}_select.log", f"{ds}_{tag}_select_budgets",
             gb=4.5, hours=3, **gate)

    # 5. direct checkpoint
    wait_ckpt(ck / f"{a.direct}_step{final}.pt")
    sel_d = f"{tag}_val_select_direct"
    if not (work / "select" / f"{sel_d}.json").exists():
        call("bench_eval.py", ["select", ds, "--arm", f"direct={a.direct}", "--steps", a.steps, "--tag", sel_d],
             logs / f"{tag}_select.log", f"{ds}_{tag}_select_direct", gb=4.5, hours=1, **gate)
    direct_ck = f"{a.direct}_step{json.loads((work / 'select' / f'{sel_d}.json').read_text(encoding='utf-8'))['direct']['chosen_step']}"

    # 6. routes
    rtag = f"{tag}_test"
    if not (work / "eval" / f"{rtag}_summary.json").exists():
        args = ["routes", ds, "--arm", f"meta={meta_ck}.pt", "--arm", f"direct={direct_ck}.pt",
                "--repeats", str(a.repeats), "--tag", rtag, "--route-set", a.route_set]
        if a.route_set == "full":
            args += ["--budgets", str(budgets)]
            if a.full_ft:
                args += ["--ft-budgets", str(ft)]
        call("bench_eval.py", args, logs / f"{tag}_routes.log", f"{ds}_{tag}_routes", gb=3.7, hours=4, **gate)

    # 7. source-budget sweep
    if a.msweep and not (work / "eval" / f"{tag}_msweep_summary.json").exists():
        call("bench_extras.py", ["msweep", ds, "--ckpt", meta_ck, "--repeats", str(a.repeats),
                                 "--tag", f"{tag}_msweep"], logs / f"{tag}_msweep.log", f"{ds}_{tag}_msweep",
             gb=3.7, hours=2, **gate)

    # 8. cost
    call("bench_extras.py", ["cost", ds, "--tag", rtag], logs / f"{tag}_extras.log")
    print("chain done", meta_ck, direct_ck, flush=True)


if __name__ == "__main__":
    main()

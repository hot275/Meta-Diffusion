"""Stop rule for one route matrix, fixed on 14 Nov 2026 before any of its results were seen
(protocol): if repeats 0-1 are complete and all repeats cannot finish by the
deadline (16 Nov 06:00 UTC), stop after the last complete repeat and report that number of
repeats as the deviation.

The routes step runs its episodes by repeat (bench_eval cmd_routes), so a stop leaves complete,
balanced repeats. This guard polls the rows file every 5 minutes. When a repeat completes, it
predicts the end of the next one from the duration of the last; if that end is past the
deadline and at least --min-repeats are complete, it stops the step at once (the next, partial
repeat would not be used). At the deadline it stops the step as soon as --min-repeats are
complete. It then writes the summary from complete repeats only (bench_eval summarise
--repeats-done N), the cost table, and a NOTE in GPU_JOBS.log.

Pauses (15 Nov 2026: the E2 routes were paused at 00:20 UTC to free memory for A1). The
step may end without its summary and start again later under the same job name; it resumes
from the rows on disk. An END without the summary file is a pause, not the end: the guard
waits for the next START. Repeat durations count only the time the step runs (its START-END
intervals in GPU_JOBS.log), and a repeat's completion time is the newest sample file of its
episodes (each written just before its rows), so the prediction is unaffected by the pause and
by a restart of the guard. If the step is still paused at the deadline with at least
--min-repeats complete, the guard writes the summary from them, as for a stop.

usage: python routes_guard.py DATASET --tag e2_test --job miniimagenet_e2_routes \
           --deadline 2026-11-16T06:00:00Z [--repeats 4] [--min-repeats 2]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402
from bench_eval import read_rows, safe  # noqa: E402

PY = str(HERE.parents[1] / ".venv" / "Scripts" / "python.exe")
JOBS_LOG = HERE.parent / "GPU_JOBS.log"
UTC = dt.timezone.utc


def now() -> dt.datetime:
    return dt.datetime.now(UTC)


def log(msg: str) -> None:
    print(f"{now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def job_runs(job: str) -> list[list]:
    """[pid, start, end or None] for every run of the job in GPU_JOBS.log, oldest first."""
    runs: list[list] = []
    for line in JOBS_LOG.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[2] != "benchmarks" or parts[3] != job:
            continue
        if parts[1] == "START":
            runs.append([int(parts[4].split("=")[1]), dt.datetime.fromisoformat(parts[0]), None])
        elif parts[1] == "END" and runs and runs[-1][2] is None and parts[4] == f"pid={runs[-1][0]}":
            runs[-1][2] = dt.datetime.fromisoformat(parts[0])
    return runs


def active(runs: list[list], t1: dt.datetime, t2: dt.datetime) -> dt.timedelta:
    """Time within [t1, t2] during which the step was running."""
    total = dt.timedelta(0)
    for _, s, e in runs:
        lo, hi = max(s, t1), min(e or now(), t2)
        if hi > lo:
            total += hi - lo
    return total


def cells(dataset: str, split: str = "test") -> set[tuple[str, str]]:
    pools = json.loads((bc.WORK / dataset / "pools.json").read_text(encoding="utf-8"))
    return {tuple(k.split(":")[1:]) for k in pools["pools"] if k.startswith(f"{split}:") and k.count(":") == 2}


def complete(dataset: str, rows: list[dict], arms: list[str]) -> int:
    have = {(r["repeat"], r["arm"], r["class_name"], str(r["relation"])) for r in rows}
    want = cells(dataset)
    assert want, "no test cells in pools.json"
    n = 0
    while all((n, a, c, rel) in have for a in arms for c, rel in want):
        n += 1
    return n


def done_times(dataset: str, tag: str, rows: list[dict], arms: list[str], n: int) -> dict[int, dt.datetime]:
    """Completion time of each of the first n repeats: the newest sample file of its episodes."""
    sdir = bc.WORK / dataset / "samples" / tag
    out = {}
    for r in range(n):
        eps = {x["episode_id"] for x in rows if x["repeat"] == r}
        ts = [(sdir / f"{safe(e)}__{a}.npz").stat().st_mtime for e in eps for a in arms]
        out[r] = dt.datetime.fromtimestamp(max(ts), UTC)
    return out


def stop_tree(pid: int) -> None:
    ps = (f"$p = {pid}; $kids = Get-CimInstance Win32_Process | Where-Object {{ $_.ParentProcessId -eq $p }} | "
          "ForEach-Object { $_.ProcessId }; Stop-Process -Id (@($p) + @($kids)) -Force -Confirm:$false "
          "-ErrorAction SilentlyContinue")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)


def finish(a, deadline: dt.datetime, n: int, pid: int | None) -> None:
    """Stop the running step (pid given) or leave the paused one, then summarise repeats 0..n-1."""
    if pid is not None:
        log(f"stopping {a.job} pid={pid} after {n} complete repeats")
        stop_tree(pid)
        time.sleep(30)
        what = f"pid={pid} stopped by routes_guard.py after {n} complete repeats of {a.repeats}"
    else:
        log(f"{a.job} still paused at the deadline with {n} complete repeats")
        what = (f"still paused at the deadline; routes_guard.py summarises its {n} complete repeats of "
                f"{a.repeats} (a later resume of this step must not be used)")
    with JOBS_LOG.open("a", encoding="utf-8") as j:
        j.write(f"{now():%Y-%m-%dT%H:%M:%S+00:00} NOTE  benchmarks {a.job} {what}: the rule fixed on 14 Nov "
                f"before any result (stop at the last complete repeat if all cannot finish by "
                f"{deadline:%d %b %H:%M} UTC)\n")
    r = subprocess.run([PY, str(HERE / "bench_eval.py"), "summarise", a.dataset, "--tag", a.tag,
                        "--repeats-done", str(n)], cwd=str(HERE), capture_output=True, text=True)
    log(f"summary from repeats 0..{n - 1}: rc={r.returncode}")
    r = subprocess.run([PY, str(HERE / "bench_extras.py"), "cost", a.dataset, "--tag", a.tag],
                       cwd=str(HERE), capture_output=True, text=True)
    log(f"cost table: rc={r.returncode}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--tag", required=True, help="route matrix tag, e.g. e2_test")
    ap.add_argument("--job", required=True, help="GPU_JOBS.log name of the routes step")
    ap.add_argument("--deadline", required=True, help="UTC, e.g. 2026-11-16T06:00:00Z")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--min-repeats", type=int, default=2)
    ap.add_argument("--poll", type=int, default=300)
    a = ap.parse_args(argv)
    deadline = dt.datetime.fromisoformat(a.deadline.replace("Z", "+00:00"))
    assert deadline.tzinfo is not None
    ev = bc.WORK / a.dataset / "eval"
    summary = ev / f"{a.tag}_summary.json"
    rows_path = ev / f"{a.tag}_rows.jsonl"
    log(f"guard for {a.job} ({a.tag}); deadline {deadline:%Y-%m-%d %H:%M} UTC; "
        f"stop only with >= {a.min_repeats} complete repeats; pause-aware")
    warned = False
    seen: set[int] = set()

    def state() -> tuple[list[dict], list[str], int]:
        rows = read_rows(rows_path)
        cfg = ev / f"{a.tag}_config.json"
        arms = sorted(json.loads(cfg.read_text(encoding="utf-8"))["arms"]) if cfg.exists() else []
        n = complete(a.dataset, rows, arms) if arms else 0
        if n:
            for r, t in done_times(a.dataset, a.tag, rows, arms, n).items():
                if r not in seen:
                    seen.add(r)
                    log(f"repeat {r} complete (its last sample file: {t:%Y-%m-%d %H:%M:%S} UTC)")
        return rows, arms, n

    while True:
        # wait for a run of the step (the first, or the resume after a pause)
        while True:
            runs = job_runs(a.job)
            running = bool(runs) and runs[-1][2] is None
            if summary.exists() and not running:
                log(f"{summary.name} exists and the step is not running: nothing to guard")
                return
            if running:
                break
            _, _, n = state()
            if now() >= deadline:
                if n >= a.min_repeats:
                    finish(a, deadline, n, None)
                    return
                if not warned:
                    log(f"deadline passed while paused with {n} complete repeats (< {a.min_repeats}): continuing")
                    warned = True
            time.sleep(a.poll)
        pid, t0 = runs[-1][0], runs[-1][1]
        log(f"routes step running: pid={pid}, started {t0:%Y-%m-%d %H:%M} (run {len(runs)})")
        while True:
            rows, arms, n = state()
            runs = job_runs(a.job)
            if runs[-1][0] != pid or runs[-1][2] is not None:     # ended (or ended and restarted)
                if summary.exists() and runs[-1][2] is not None:
                    log(f"routes step ended by itself with its summary ({n} complete repeats)")
                    return
                log(f"routes step pid={pid} ended without its summary, {n} complete repeats: "
                    f"a pause (or a failure); waiting for the next START")
                break
            stop = False
            if a.min_repeats <= n < a.repeats:
                done = done_times(a.dataset, a.tag, rows, arms, n)
                begin = done[n - 2] if n >= 2 else runs[0][1]
                last = active(runs, begin, done[n - 1])          # running time of the last repeat
                eta = now() + max(last - active(runs, done[n - 1], now()), dt.timedelta(0))
                if eta > deadline:
                    log(f"repeat {n} would end about {eta:%Y-%m-%d %H:%M} UTC (last repeat ran "
                        f"{last.total_seconds() / 3600:.2f} h), past the deadline")
                    stop = True
                elif now() >= deadline:
                    stop = True
            elif now() >= deadline and not warned:
                log(f"deadline passed with {n} complete repeats (< {a.min_repeats}): continuing")
                warned = True
            if stop:
                finish(a, deadline, n, pid)
                return
            time.sleep(a.poll)


if __name__ == "__main__":
    main()

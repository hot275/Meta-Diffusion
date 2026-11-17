"""One live copy per job: an exclusive OS lock on a file, held until the process exits.

The operating system releases the lock when the process ends, including on a crash or a
kill, so a stale lock cannot block a restart. A second process asking for the same lock
raises at once. Added after two copies of CUT relation 0 ran together on 2026-11-11 15:02
(an orphaned launcher survived TaskStop and launched outside gpu_gate.sh).
"""
from __future__ import annotations

import os
from pathlib import Path

_held = []          # keep the handles open for the life of the process


def hold_job_lock(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    f.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        f.close()
        raise RuntimeError(f"another live process holds {path}: a copy of this job is already running") from e
    _held.append(f)
    path.with_suffix(".pid").write_text(f"{os.getpid()}\n", encoding="utf-8")

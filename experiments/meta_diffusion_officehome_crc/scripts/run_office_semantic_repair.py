"""Durable, sequential runner for the authorized validation pilot.

Every subprocess has a durable console log. Status records distinguish launch,
completion and failure; a failed stage stops the pipeline.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
OUT = REPO / "experiments/meta_diffusion_officehome_crc/officehome/semantic_repair_v1"


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logs = OUT / "console"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONUTF8="1", HF_HOME=str(REPO / ".hf-office-crc"), HF_HUB_OFFLINE="1")
    status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "completed": [], "state": "running"}

    def run(name, script, args, completion):
        if completion.exists():
            status["completed"].append({"stage": name, "existing_completion": str(completion)})
            return
        status.update(stage=name, stage_started=time.strftime("%Y-%m-%d %H:%M:%S"))
        write(OUT / "pipeline_status.json", status)
        cmd = [sys.executable, "-u", str(script), *map(str, args)]
        with open(logs / f"{name}.log", "w", encoding="utf-8") as log:
            log.write(json.dumps(cmd) + "\n"); log.flush()
            result = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state="failed", returncode=result.returncode, console=str(logs / f"{name}.log"))
            write(OUT / "pipeline_status.json", status)
            raise RuntimeError(f"{name} failed; see {logs / f'{name}.log'}")
        if not completion.exists():
            status.update(state="failed", error="process exited without completion artifact")
            write(OUT / "pipeline_status.json", status)
            raise RuntimeError(f"Missing completion artifact {completion}")
        status["completed"].append({"stage": name, "completion": str(completion)})
        write(OUT / "pipeline_status.json", status)

    try:
        run("smoke", SCRIPTS / "train_office_semantic_repair.py",
            ["--arm", "dino_semantic_cfg", "--steps", 2, "--tag", "smoke"],
            OUT / "smoke/dino_semantic_cfg/complete.json")
        for arm in ("cnn_continue", "dino", "dino_semantic", "dino_semantic_cfg"):
            folder = OUT / "pilot" / arm
            run(f"train_{arm}", SCRIPTS / "train_office_semantic_repair.py", ["--arm", arm, "--steps", 2000], folder / "complete.json")
            run(f"evaluate_{arm}", SCRIPTS / "evaluate_office_semantic_repair.py", [folder / "step2000.pt"], folder / "validation/metrics.json")
        status.update(state="pilot_complete", completed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        write(OUT / "pipeline_status.json", status)
    except BaseException as error:
        status.update(state="failed", error=str(error))
        write(OUT / "pipeline_status.json", status)
        raise


if __name__ == "__main__":
    main()

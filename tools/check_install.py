"""Check a fresh clone before any experiment is started. No dataset and no GPU are needed.

    python tools/check_install.py            compile every file, run the dataset-free tests
    python tools/check_install.py --smoke    also train and evaluate a very small Gaussian-mixture model on the CPU

Every step is reported; the exit code is non-zero if a step fails.
"""
import compileall
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TESTS = ["tests.test_score_identity", "tests.test_backbone_swap", "tests.test_gmm_analytic", "tests.test_adaptation_controls",
         "tests.test_document_conformance"]


def run(label, cmd, cwd=REPO):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("%-4s %s" % ("ok" if r.returncode == 0 else "FAIL", label))
    if r.returncode:
        print((r.stdout + r.stderr)[-1500:])
    return r.returncode == 0


ok = compileall.compile_dir(str(REPO), quiet=1, rx=__import__("re").compile(r"[\\/]\.(git|hf-office-crc|venv)"))
print("%-4s %s" % ("ok" if ok else "FAIL", "every Python file compiles"))
for t in TESTS:
    ok = run(t, [sys.executable, "-m", t]) and ok
if "--smoke" in sys.argv:
    ok = run("Gaussian-mixture smoke run (CPU)", [sys.executable, "-m", "runner.stage1_gmm", "--steps", "300", "--k", "4", "--n-train-tasks", "16", "--n-test-tasks", "8", "--eval-tasks", "4", "--seed", "1"]) and ok
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)

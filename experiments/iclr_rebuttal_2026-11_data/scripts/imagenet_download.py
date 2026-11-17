"""ILSVRC-2012 (Hugging Face ILSVRC/imagenet-1k, gated; terms accepted on 2026-11-11).

Downloads data/train-* and data/validation-* at a pinned revision with a few parallel workers,
then checks every file's size and SHA-256 against the LFS metadata of that revision.
The token is read by huggingface_hub from its default location; this script never reads,
prints or logs it.

Usage:
  python -I imagenet_download.py list  <out_json>
  python -I imagenet_download.py fetch <out_json> <local_dir> [--workers 3]
  python -I imagenet_download.py check <out_json> <local_dir> <result_json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO, REV = "ILSVRC/imagenet-1k", "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"


def cmd_list(a):
    from huggingface_hub import HfApi
    files = []
    for f in HfApi().list_repo_tree(REPO, repo_type="dataset", revision=REV, path_in_repo="data",
                                    recursive=True, expand=True):
        name = getattr(f, "path", "")
        if not name.endswith(".parquet") or not (name.startswith("data/train-") or name.startswith("data/validation-")):
            continue
        lfs = getattr(f, "lfs", None)
        sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        files.append({"path": name, "size": int(f.size), "sha256": sha})
    files.sort(key=lambda x: x["path"])
    n_tr = sum(1 for x in files if x["path"].startswith("data/train-"))
    n_va = len(files) - n_tr
    assert all(x["sha256"] for x in files), "missing LFS sha256"
    Path(a.out).write_text(json.dumps({"repo": REPO, "revision": REV, "files": files}, indent=1), encoding="utf-8")
    print(f"train files {n_tr}, validation files {n_va}, bytes {sum(x['size'] for x in files):,}")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_fetch(a):
    from huggingface_hub import hf_hub_download
    spec = json.loads(Path(a.out).read_text(encoding="utf-8"))
    local = Path(a.local_dir)
    todo = [f for f in spec["files"]
            if not ((local / f["path"]).exists() and (local / f["path"]).stat().st_size == f["size"])]
    print(f"{len(todo)} of {len(spec['files'])} files to fetch", flush=True)
    t0 = time.time()

    def one(f):
        for attempt in range(8):
            try:
                hf_hub_download(REPO, f["path"], repo_type="dataset", revision=REV, local_dir=str(local))
                return f["path"], True, ""
            except Exception as e:                    # retried; the last error is reported
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(15 * (attempt + 1))
        return f["path"], False, err

    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(one, f) for f in todo]):
            path, ok, err = fut.result()
            done += 1
            print(f"{'OK' if ok else 'FAIL'} {path} ({done}/{len(todo)}, {time.time() - t0:.0f}s) {err}", flush=True)
    print("FETCH_DONE", flush=True)


def cmd_check(a):
    spec = json.loads(Path(a.out).read_text(encoding="utf-8"))
    local = Path(a.local_dir)
    res, bad = [], []
    for f in spec["files"]:
        p = local / f["path"]
        size = p.stat().st_size if p.exists() else -1
        sha = sha_file(p) if size == f["size"] else None
        ok = size == f["size"] and sha == f["sha256"]
        res.append({**f, "local_size": size, "local_sha256": sha, "ok": ok})
        if not ok:
            bad.append(f["path"])
    Path(a.result).write_text(json.dumps({"repo": REPO, "revision": REV, "n_files": len(res),
                                          "bad": bad, "files": res}, indent=1), encoding="utf-8")
    print(f"{len(res) - len(bad)} of {len(res)} files verified; bad: {bad[:10]}")
    assert not bad


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list"); s.add_argument("out")
    s = sub.add_parser("fetch"); s.add_argument("out"); s.add_argument("local_dir"); s.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("check"); s.add_argument("out"); s.add_argument("local_dir"); s.add_argument("result")
    a = ap.parse_args()
    {"list": cmd_list, "fetch": cmd_fetch, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()

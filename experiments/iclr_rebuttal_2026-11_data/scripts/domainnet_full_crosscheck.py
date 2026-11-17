"""Full cross-check of the frozen DomainNet build (made from the Hugging Face copy) against the
complete official BU archives: every image in the cleaned lists is read from the official zip
(zipfile verifies its CRC-32) and its SHA-256 is compared with the sha256 column of the audit
table built from the copy. Read-only; run with `python -I`.

Usage: python -I domainnet_full_crosscheck.py <bu_download_dir> <audit_dir> <out_json>
"""
import csv
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DOMAINS = ("clipart", "painting", "real", "sketch")


def check(args):
    bu, adir, dom = args
    want = {r["id"]: r["sha256"] for r in csv.DictReader((Path(adir) / f"images_{dom}.csv").open(encoding="utf-8"))}
    bad, missing, n = [], [], 0
    with zipfile.ZipFile(Path(bu) / dom / f"{dom}.zip") as z:
        assert z.testzip() is None, f"CRC failure in {dom}.zip"
        names = set(z.namelist())
        for i, sha in want.items():
            if i not in names:
                missing.append(i); continue
            if hashlib.sha256(z.read(i)).hexdigest() != sha:
                bad.append(i)
            n += 1
        members = sum(1 for x in z.infolist() if not x.is_dir())
    return dom, {"listed": len(want), "compared": n, "mismatched": len(bad), "missing_from_zip": len(missing),
                 "zip_file_members": members, "mismatch_examples": bad[:10], "missing_examples": missing[:10]}


def main():
    bu, adir, out = sys.argv[1:4]
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(check, [(bu, adir, d) for d in DOMAINS]))
    tot = {"compared": sum(v["compared"] for v in res.values()),
           "mismatched": sum(v["mismatched"] for v in res.values()),
           "missing_from_zip": sum(v["missing_from_zip"] for v in res.values())}
    Path(out).write_text(json.dumps({"per_domain": res, "total": tot}, indent=1), encoding="utf-8")
    print(json.dumps({"per_domain": res, "total": tot}, indent=1))
    assert tot["mismatched"] == 0 and tot["missing_from_zip"] == 0 and tot["compared"] == 362470
    print("FULL CROSS-CHECK PASSED")


if __name__ == "__main__":
    main()

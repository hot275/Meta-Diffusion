"""List every member of a zip, descending into zips stored inside it (one level).

Read-only; run with `python -I`. Writes one line per file: "<outer>!<inner path>\t<size>".
Prints file counts grouped by the first `depth` path components.

Usage: python -I list_nested_zip.py <zip> <out_txt> [depth]
"""
import sys
import zipfile
from collections import Counter
from pathlib import PurePosixPath

path, out, depth = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
lines, groups = [], Counter()
with zipfile.ZipFile(path) as z:
    for info in z.infolist():
        if info.is_dir():
            continue
        lines.append(f"{info.filename}\t{info.file_size}")
        if info.filename.lower().endswith(".zip"):
            with z.open(info) as fh, zipfile.ZipFile(fh) as inner:
                for ii in inner.infolist():
                    if ii.is_dir():
                        continue
                    lines.append(f"{info.filename}!{ii.filename}\t{ii.file_size}")
                    p = PurePosixPath(ii.filename).parts
                    groups[(info.filename,) + p[:depth]] += 1
        else:
            groups[PurePosixPath(info.filename).parts[:depth + 1]] += 1
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for k, v in sorted(groups.items()):
    print(v, "/".join(k))

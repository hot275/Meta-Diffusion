"""Extract only the cleaned-list members of one DomainNet zip into a new, empty directory.

Run with `python -I`. Member names are checked; the leading "<domain>/" is stripped, so that
<extracted_root>/<domain>/<class>/<file> == <extracted_root>/ + the path in the official list.

Usage: python -I extract_listed.py <download_dir> <extracted_root> <domain>
"""
import sys
import zipfile
from pathlib import Path, PurePosixPath

dl, root, dom = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dest = root / dom
if dest.exists() and any(dest.iterdir()):
    raise FileExistsError(f"{dest} is not empty")
dest.mkdir(parents=True, exist_ok=True)
listed = set()
for split in ("train", "test"):
    for line in (dl / "txt" / f"{dom}_{split}.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            listed.add(line.rsplit(" ", 1)[0])
n = 0
dest_res = dest.resolve()
with zipfile.ZipFile(dl / dom / f"{dom}.zip") as z:
    for info in z.infolist():
        if info.is_dir() or info.filename not in listed:
            continue
        p = PurePosixPath(info.filename)
        assert not p.is_absolute() and ".." not in p.parts and ":" not in info.filename, info.filename
        assert p.parts[0] == dom and len(p.parts) == 3, info.filename
        target = (dest / p.parts[1] / p.parts[2]).resolve()
        assert dest_res in target.parents, target
        target.parent.mkdir(exist_ok=True)
        data = z.read(info)
        assert len(data) == info.file_size
        target.write_bytes(data)
        n += 1
on_disk = sum(1 for _ in dest.rglob("*") if _.is_file())
assert n == len(listed) == on_disk, (n, len(listed), on_disk)
print(f"{dom}: extracted {n} listed images to {dest}")

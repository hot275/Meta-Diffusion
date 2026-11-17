"""Verify and materialize the recovered Fitzpatrick17k archive.

The SFU release renames every image.  This script treats that archive only as a
byte-recovery source: every member is mapped through SFU's metadata to the
official Fitzpatrick17k ``md5hash``, then its content MD5 is recomputed.  Only
images present in the published Fitzpatrick17k-C cleaning allow-list are
materialized for training.

Example
-------
python scripts/verify_fitz_archive.py \
  --source-root os.path.join(os.environ.get("META_DIFF_DATA_ROOT", "data"), "fitzpatrick17k") \
  --output-root os.path.join(os.environ.get("META_DIFF_DATA_ROOT", "data"), "fitzpatrick17k_verified")
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path


ARCHIVE_NAME = "Fitzpatrick17k_CategorizedAbbrvs.zip"
ARCHIVE_BYTES = 1_422_904_980
ARCHIVE_MD5 = "8f2640a6a45bbaf5c9b776d2d68fccc6"
OFFICIAL_ROWS = 16_577
CLEAN_ROWS = 11_394
BUFFER_SIZE = 1024 * 1024


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BUFFER_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def unique_by(rows: list[dict[str, str]], key: str, name: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row[key]
        if value in result:
            raise ValueError(f"duplicate {key} in {name}: {value}")
        result[value] = row
    return result


def verify_metadata(
    official_rows: list[dict[str, str]],
    sfu_rows: list[dict[str, str]],
    clean_rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], set[str]]:
    official = unique_by(official_rows, "md5hash", "official CSV")
    sfu_by_hash = unique_by(sfu_rows, "md5hash", "SFU metadata")
    sfu_by_name = unique_by(sfu_rows, "new_img_name", "SFU metadata")
    clean = unique_by(clean_rows, "md5hash", "Fitzpatrick17k-C")

    if len(official) != OFFICIAL_ROWS or len(sfu_by_hash) != OFFICIAL_ROWS:
        raise ValueError(
            f"expected {OFFICIAL_ROWS} official/SFU rows, got "
            f"{len(official)}/{len(sfu_by_hash)}"
        )
    if set(official) != set(sfu_by_hash):
        raise ValueError("SFU metadata hashes are not a bijection with the official CSV")
    if len(clean) != CLEAN_ROWS or not set(clean).issubset(official):
        raise ValueError(
            f"expected a {CLEAN_ROWS}-row cleaned subset of the official CSV, got {len(clean)}"
        )

    label_mismatches = []
    fst_mismatches = []
    for md5hash, row in sfu_by_hash.items():
        reference = official[md5hash]
        if row["label"] != reference["label"]:
            label_mismatches.append(md5hash)
        if row["fitzpatrick"] != reference["fitzpatrick_scale"]:
            fst_mismatches.append(md5hash)
    if label_mismatches or fst_mismatches:
        raise ValueError(
            "SFU metadata disagrees with official labels: "
            f"labels={len(label_mismatches)}, Fitzpatrick={len(fst_mismatches)}"
        )
    return official, sfu_by_name, set(clean)


def write_provenance(output_root: Path, summary: dict[str, object]) -> None:
    text = f"""# Fitzpatrick17k verified recovery

This directory was materialized from the SFU Fitzpatrick17k-Renamed archive only after
matching every image byte-for-byte to the `md5hash` in the original Fitzpatrick17k CSV.
The training image directory contains only rows retained by the published
Fitzpatrick17k-C cleaned metadata.

## Verification summary

- Official rows recovered and content-hash verified: {summary['official_verified']}
- Cleaned rows materialized for training: {summary['clean_materialized']}
- Rows excluded by Fitzpatrick17k-C: {summary['excluded_by_cleaning']}
- Archive MD5: `{summary['archive_md5']}`
- Archive source: https://zenodo.org/records/11101338
- Original dataset: https://github.com/mattgroh/fitzpatrick17k
- SFU quality-analysis project: https://derm.cs.sfu.ca/critique/

## Attribution and licences

The underlying Fitzpatrick17k images and annotations retain the original attribution to
Groh et al., *Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology
with the Fitzpatrick 17k Dataset* (CVPR Workshops, 2021).  The original project states
CC BY-NC-SA 3.0 for the source images.  The SFU corrected/renamed derivative is attributed
to Abhishek, Jain, and Hamarneh, *Investigating the Quality of DermaMNIST and
Fitzpatrick17k Dermatological Image Datasets* (Scientific Data, 2025); Zenodo record
11101338 identifies its licence as CC BY-NC 4.0.  Use must satisfy the applicable original
and derivative terms; this recovery does not replace either source's provenance or licence.

`fitzpatrick17k.csv` is the authoritative original annotation table.  `Fitzpatrick17k-C.csv`
is used only as the exclusion/cleaning allow-list.  `manifest.csv` records the byte-level
verification result for every official row.
"""
    (output_root / "ATTRIBUTION_AND_PROVENANCE.md").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(os.environ.get("META_DIFF_DATA_ROOT", "data"), "fitzpatrick17k"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("META_DIFF_DATA_ROOT", "data"), "fitzpatrick17k_verified"),
    )
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    recovery = source_root / "recovery"
    archive = recovery / ARCHIVE_NAME
    official_csv = source_root / "fitzpatrick17k.csv"
    sfu_csv = recovery / "metadata_updated.csv"
    clean_csv = recovery / "Fitzpatrick17k-C.csv"
    output_root = args.output_root.resolve()
    image_root = output_root / "images"

    for path in (archive, official_csv, sfu_csv, clean_csv):
        if not path.is_file():
            raise FileNotFoundError(path)
    if archive.stat().st_size != ARCHIVE_BYTES:
        raise ValueError(
            f"archive size mismatch: {archive.stat().st_size} != {ARCHIVE_BYTES}"
        )
    archive_md5 = file_md5(archive)
    if archive_md5 != ARCHIVE_MD5:
        raise ValueError(f"archive MD5 mismatch: {archive_md5} != {ARCHIVE_MD5}")

    official_rows = read_csv(official_csv)
    sfu_rows = read_csv(sfu_csv)
    clean_rows = read_csv(clean_csv)
    official, sfu_by_name, clean_hashes = verify_metadata(
        official_rows, sfu_rows, clean_rows
    )

    output_root.mkdir(parents=True, exist_ok=True)
    image_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    seen: set[str] = set()
    verified = 0
    materialized = 0
    cached = 0

    with zipfile.ZipFile(archive) as bundle:
        members = [member for member in bundle.infolist() if not member.is_dir()]
        if len(members) != OFFICIAL_ROWS:
            raise ValueError(f"expected {OFFICIAL_ROWS} archive files, got {len(members)}")

        for index, member in enumerate(members, 1):
            renamed = Path(member.filename).name
            mapping = sfu_by_name.get(renamed)
            if mapping is None:
                raise ValueError(f"archive member absent from SFU metadata: {member.filename}")
            expected = mapping["md5hash"].lower()
            if expected in seen:
                raise ValueError(f"archive contains the same official row twice: {expected}")
            seen.add(expected)

            eligible = expected in clean_hashes
            suffix = Path(renamed).suffix.lower() or ".jpg"
            destination = image_root / f"{expected}{suffix}"
            temporary = destination.with_suffix(destination.suffix + ".part")
            digest = hashlib.md5()
            n_bytes = 0

            with bundle.open(member) as source:
                target = None
                try:
                    if eligible and not destination.exists():
                        target = temporary.open("wb")
                    while True:
                        block = source.read(BUFFER_SIZE)
                        if not block:
                            break
                        digest.update(block)
                        n_bytes += len(block)
                        if target is not None:
                            target.write(block)
                finally:
                    if target is not None:
                        target.close()

            actual = digest.hexdigest()
            match = actual == expected
            if not match:
                if temporary.exists():
                    temporary.unlink()
                raise ValueError(
                    f"content MD5 mismatch for {member.filename}: {actual} != {expected}"
                )
            verified += 1

            if eligible:
                if destination.exists():
                    if file_md5(destination) != expected:
                        raise ValueError(f"existing output has wrong MD5: {destination}")
                    cached += 1
                    if temporary.exists():
                        temporary.unlink()
                else:
                    os.replace(temporary, destination)
                    materialized += 1

            manifest.append(
                {
                    "md5hash": expected,
                    "label": official[expected]["label"],
                    "fitzpatrick_scale": official[expected]["fitzpatrick_scale"],
                    "archive_member": member.filename,
                    "bytes": n_bytes,
                    "actual_md5": actual,
                    "verified": match,
                    "clean_eligible": eligible,
                    "materialized_path": str(destination) if eligible else "",
                }
            )
            if index % 1000 == 0 or index == len(members):
                print(
                    f"{index}/{len(members)} verified; "
                    f"clean materialized={materialized}, cached={cached}",
                    flush=True,
                )

    if seen != set(official):
        raise ValueError("verified archive hashes are not a bijection with the official CSV")
    if verified != OFFICIAL_ROWS or materialized + cached != CLEAN_ROWS:
        raise ValueError(
            f"unexpected final counts: verified={verified}, clean={materialized + cached}"
        )

    shutil.copy2(official_csv, output_root / "fitzpatrick17k.csv")
    shutil.copy2(sfu_csv, output_root / "metadata_updated.csv")
    shutil.copy2(clean_csv, output_root / "Fitzpatrick17k-C.csv")
    near_duplicates = source_root / "near_duplicates.csv"
    if near_duplicates.is_file():
        shutil.copy2(near_duplicates, output_root / "near_duplicates.csv")
    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    summary = {
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_md5": archive_md5,
        "official_verified": verified,
        "clean_materialized": materialized + cached,
        "newly_materialized": materialized,
        "already_cached": cached,
        "excluded_by_cleaning": verified - (materialized + cached),
        "manifest": str(manifest_path),
        "images": str(image_root),
    }
    (output_root / "verification_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_provenance(output_root, summary)
    (output_root / "VERIFIED_READY").write_text(
        "All recovered bytes match the official Fitzpatrick17k md5hash values.\n",
        encoding="ascii",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

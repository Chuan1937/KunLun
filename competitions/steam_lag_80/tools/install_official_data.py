"""Safely install the authenticated competition data.zip on a private server.

Example:
  python tools/install_official_data.py /path/to/data.zip --destination ./data
The ZIP is NOT added to Git and is never uploaded by this command.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

REQUIRED = (
    "train/optimal_lag_days.csv",
    "train/well_group_info.csv",
    "train/well_inj_data.csv",
    "train/well_prod_data.csv",
    "test/test_optimal_lag_days.csv",
    "test/well_group_info.csv",
    "test/well_inj_data.csv",
    "test/well_prod_data.csv",
)
EXPECTED_SHA256 = "b996a1062379a16021139aea35128e1db92285ed7abde9dd420e2545a5a5eef8"


def install(path, destination, force=False, allow_other_hash=False):
    path = Path(path)
    destination = Path(destination)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        print("[WARNING] ZIP SHA256 differs from the officially supplied file.")
        if not allow_other_hash:
            raise RuntimeError("Unexpected input ZIP. Inspect manually or pass --allow-other-hash.")
    with zipfile.ZipFile(path) as src:
        members = {n: item for n, item in ((f.filename, f) for f in src.infolist())
                   if not item.is_dir()}
        normalized = {}
        for name, item in members.items():
            pp = PurePosixPath(name)
            if pp.is_absolute() or ".." in pp.parts or "\\" in name:
                raise ValueError("Unsafe archive path: " + name)
            parts = list(pp.parts)
            if parts and parts[0] == "data":
                parts = parts[1:]
            if len(parts) != 2 or parts[0] not in {"train", "test"}:
                raise ValueError("Unexpected ZIP file: " + name)
            key = "/".join(parts)
            if key in normalized:
                raise ValueError("Duplicate ZIP entry: " + key)
            normalized[key] = item
        missing = sorted(set(REQUIRED) - set(normalized))
        if missing:
            raise ValueError("Missing official CSV: " + ", ".join(missing))
        if destination.exists() and any(destination.iterdir()) and not force:
            raise FileExistsError(f"Destination is nonempty: {destination}; choose new path or --force")
        destination.mkdir(parents=True, exist_ok=True)
        for key in REQUIRED:
            out = destination / key
            out.parent.mkdir(parents=True, exist_ok=True)
            # Refuse archive bombs (limit each extracted file to 150 MiB).
            if normalized[key].file_size > 150 * 1024 * 1024:
                raise ValueError(f"Unexpectedly large file: {key}")
            with src.open(normalized[key]) as f, out.open("wb") as dst:
                shutil.copyfileobj(f, dst)
    print(f"Installed {len(REQUIRED)} original competition CSV files in {destination}")
    print(f"Source SHA256: {digest}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", help="Official data.zip file")
    p.add_argument("--destination", default="./data")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-other-hash", action="store_true")
    args = p.parse_args()
    install(args.archive, args.destination, args.force, args.allow_other_hash)


if __name__ == "__main__":
    main()

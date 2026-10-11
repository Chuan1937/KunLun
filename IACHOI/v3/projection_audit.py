"""Row-key stamping and verification for precomputed FM projection files.

Time-MoE / MantisV2 PCA projections are precomputed on the build host and
shipped inside the submission package. They are row-aligned arrays, so the
package must prove which rows they belong to: this module stamps each
projection with canonical row keys and a dataset fingerprint, and verifies
both before inference. A projection built for different rows (or a changed
dataset copy) raises instead of being silently reused (R7 engineering audit).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

KEY_FIELDS = ("group", "indicator", "date")
TRAIN_TOKENS = ("train",)
TEST_TOKENS = ("test",)


def row_keys(q):
    """Canonical (group, indicator, date) string arrays for a query frame."""
    dates = pd.to_datetime(q["PROD_DATE"]).dt.strftime("%Y-%m-%d")
    return dict(
        group=np.asarray(q["WELL_GROUP_NAME"]).astype(str),
        indicator=np.asarray(q["PROD_INDICATOR"]).astype(str),
        date=np.asarray(dates).astype(str),
    )


def keys_sha256(keys):
    """Order-sensitive SHA256 over canonical row keys."""
    h = hashlib.sha256()
    for field in KEY_FIELDS:
        values = np.asarray(keys[field]).astype(str)
        h.update(field.encode("utf8"))
        h.update(b"\x1f")
        h.update("\x1e".join(values.tolist()).encode("utf8"))
        h.update(b"\x1f")
    return h.hexdigest()


def source_files_sha256(data_dir):
    """SHA256 over every raw CSV under the data directory (sorted paths)."""
    data_dir = Path(data_dir)
    files = sorted(p for p in data_dir.rglob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no CSV inputs under {data_dir}")
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(data_dir)).encode("utf8"))
        h.update(b"\x1f")
        h.update(path.read_bytes())
        h.update(b"\x1f")
    return h.hexdigest()


def stamp_projection(path, q, data_dir):
    """Add row keys and dataset fingerprints to an existing projection."""
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    if "z" not in data.files:
        raise ValueError(f"{path}: missing 'z' array")
    z = data["z"]
    keys = row_keys(q)
    if len(z) != len(keys["group"]):
        raise ValueError(
            f"{path}: projection rows {len(z)} != query rows "
            f"{len(keys['group'])}; refusing to stamp misaligned data")
    np.savez_compressed(
        path, z=z,
        keys_group=keys["group"], keys_indicator=keys["indicator"],
        keys_date=keys["date"],
        keys_sha256=np.asarray(keys_sha256(keys)),
        source_files_sha256=np.asarray(source_files_sha256(data_dir)))
    return path


def verify_projection(path, q, data_dir):
    """Load a stamped projection after checking rows and data fingerprint."""
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    if "z" not in data.files:
        raise ValueError(f"{path}: missing 'z' array")
    if "keys_sha256" not in data.files:
        raise ValueError(
            f"{path}: projection lacks row keys/fingerprints; re-stamp it "
            "with `python -m v3.projection_audit` before inference")
    keys = row_keys(q)
    if str(data["keys_sha256"].item()) != keys_sha256(keys):
        raise ValueError(
            f"{path}: projection row keys do not match the current "
            "prediction rows; refusing to reuse stale projections")
    if "source_files_sha256" in data.files:
        stored = str(data["source_files_sha256"].item())
        if stored != source_files_sha256(data_dir):
            raise ValueError(
                f"{path}: dataset fingerprint changed since this projection "
                "was built; refusing to reuse it")
    return np.asarray(data["z"], dtype=np.float32)


def _queries(data_dir, horizon, max_rows):
    """The exact train/test query frames used by tm_final extract/head."""
    from features import read_dataset
    from run import training_queries
    ds = read_dataset(data_dir, need_test=True)
    labels = ds["labels"]
    origin = labels.PROD_DATE.max()
    qtrain = training_queries(labels, origin, horizon, max_rows)
    qtest = ds["target_raw"].copy()
    qtest["PROD_DATE"] = pd.to_datetime(qtest.PROD_DATE).dt.normalize()
    qtest["origin"] = origin
    return qtrain, qtest


def stamp_workdir(work_dir, data_dir, horizon=92, max_rows=70000):
    """Stamp every projection file of one work dir (train + test views)."""
    work = Path(work_dir)
    qtrain, qtest = _queries(data_dir, horizon, max_rows)
    stamped = []
    for path in sorted((work / "models").glob("*proj*.npz")):
        name = path.name.lower()
        if any(tok in name for tok in TRAIN_TOKENS):
            q = qtrain
        elif any(tok in name for tok in TEST_TOKENS):
            q = qtest
        else:
            raise ValueError(f"{path}: cannot decide train/test view")
        stamp_projection(path, q, data_dir)
        stamped.append(path.name)
    return stamped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", nargs="+", required=True)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    args = ap.parse_args()
    for work in args.work_dir:
        names = stamp_workdir(work, args.data_dir, args.horizon,
                              args.max_rows)
        print(f"[audit] stamped {work}: {names}")


if __name__ == "__main__":
    main()

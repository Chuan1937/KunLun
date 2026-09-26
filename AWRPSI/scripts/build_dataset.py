"""Build and cache the training dataset (features + labels) for experiments.

Run once; every downstream experiment then reads the cache instead of
re-deriving 54 k windows of features.

    python scripts/build_dataset.py --data_dir data/data --cache_dir cache
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from awrpsi.data import (  # noqa: E402
    attach_features,
    build_window_set,
    load_device_series,
    load_faults,
    truncate_at_first_fault,
)
from awrpsi.features import RollingFeatureExtractor  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/data", help="folder holding train/ and test/")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--stride_rows", type=int, default=None)
    parser.add_argument("--n_jobs", type=int, default=0)
    args = parser.parse_args()

    train_dir = Path(args.data_dir) / "train"
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    faults = load_faults(str(train_dir))
    series = load_device_series(str(train_dir))
    truncated = {d: truncate_at_first_fault(df, faults, d) for d, df in series.items()}

    kwargs = {}
    if args.stride_rows:
        kwargs["stride"] = args.stride_rows
    windows = build_window_set(truncated, faults, **kwargs)
    print(
        f"windows={len(windows)} positives={int(windows.labels.sum())} "
        f"devices={len(windows.series_by_device)} ({time.time() - started:.1f}s)",
        flush=True,
    )

    extractor = RollingFeatureExtractor()
    started = time.time()
    attach_features(windows, extractor, n_jobs=args.n_jobs)
    print(f"features {windows.feature_matrix.shape} in {time.time() - started:.1f}s", flush=True)

    out = cache_dir / "train_windows.npz"
    np.savez_compressed(
        out,
        X=windows.feature_matrix,
        y=windows.labels,
        devices=np.asarray([str(d) for d in windows.devices]),
        end_index=windows.end_index,
        fault_distance_rows=windows.fault_distance_rows,
        series_lengths=np.asarray(
            [[d, v.shape[0]] for d, v in windows.series_by_device.items()], dtype=object
        ),
        feature_names=np.asarray(extractor.feature_names, dtype=object),
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

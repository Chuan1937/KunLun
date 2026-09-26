#!/usr/bin/env python
"""Predict boiler-scaling risk for every released test slice.

Single command, no manual steps, no training data required at inference time:

    python predict.py --data_dir ./data --output ./result.csv

The trained artifact ships next to this script in ``models/``; the run is
deterministic, so re-running reproduces ``result.csv`` byte for byte.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from awrpsi.config import WINDOW_ROWS  # noqa: E402
from awrpsi.data import load_test_slices  # noqa: E402
from awrpsi.features import RollingFeatureExtractor, channel_availability  # noqa: E402
from awrpsi.pipeline import ScalingRiskModel, flag_by_fraction  # noqa: E402

DEFAULT_MODEL = HERE / "models" / "scaling_risk_model.joblib"
#: Output columns, in the order the submission template uses.
RESULT_COLUMNS = ["序号", "切片ID", "故障判断"]


def featurize_slices(values: np.ndarray, model: ScalingRiskModel, n_jobs: int) -> np.ndarray:
    """Feature matrix for a stack of raw slices, fanned out over processes."""
    extractor = RollingFeatureExtractor()
    if extractor.feature_names != model.feature_names:
        raise ValueError(
            "feature extractor and saved model disagree on the feature set; "
            "retrain with `python train.py`"
        )
    items = [(values[i], np.array([WINDOW_ROWS - 1], dtype=np.int64)) for i in range(values.shape[0])]
    return extractor.transform_parallel(items, n_jobs=n_jobs)


def resolve_data_dir(data_dir: str) -> Path:
    """Accept either the folder that directly holds ``test/`` or its parent."""
    candidate = Path(data_dir)
    for probe in (candidate, candidate / "data"):
        if (probe / "test").is_dir():
            return probe
    if candidate.is_dir() and any(candidate.glob("test_*.csv")):
        return candidate
    raise FileNotFoundError(
        f"could not find a 'test' directory under {data_dir!r}; "
        "expected the released layout <data_dir>/test/test_001.csv"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data_dir", required=True, help="released data root (contains test/)")
    parser.add_argument("--output", required=True, help="path of the result CSV to write")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="trained artifact")
    parser.add_argument(
        "--flag_fraction",
        type=float,
        default=None,
        help="override the share of slices flagged (default: value stored in the model)",
    )
    parser.add_argument(
        "--scores_out", default=None, help="optional CSV dump of the raw risk scores"
    )
    parser.add_argument("--n_jobs", type=int, default=0, help="0 = all cores")
    args = parser.parse_args()

    started = time.time()
    np.random.seed(0)

    model = ScalingRiskModel.load(args.model)
    root = resolve_data_dir(args.data_dir)
    slice_ids, values = load_test_slices(str(root))
    print(
        f"loaded {len(slice_ids)} slices of {values.shape[1]} rows from {root}",
        flush=True,
    )
    if values.shape[1] != WINDOW_ROWS:
        print(
            f"warning: slices have {values.shape[1]} rows, expected {WINDOW_ROWS}",
            flush=True,
        )

    features = featurize_slices(values, model, args.n_jobs)
    available = np.stack([channel_availability(values[i]) for i in range(values.shape[0])])
    scores = model.score(features, available)
    fraction = args.flag_fraction if args.flag_fraction is not None else model.flag_fraction
    flags = flag_by_fraction(scores, fraction)

    result = pd.DataFrame(
        {
            RESULT_COLUMNS[0]: np.arange(1, len(slice_ids) + 1, dtype=int),
            RESULT_COLUMNS[1]: slice_ids,
            RESULT_COLUMNS[2]: flags.astype(int),
        }
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False, encoding="utf-8")
    print(
        f"flagged {int(flags.sum())}/{len(slice_ids)} slices "
        f"({100.0 * fraction:.1f}%) -> {out_path} ({time.time() - started:.1f}s)",
        flush=True,
    )

    if args.scores_out:
        dump = pd.DataFrame({"切片ID": slice_ids, "risk_score": scores, "flag": flags})
        Path(args.scores_out).parent.mkdir(parents=True, exist_ok=True)
        dump.to_csv(args.scores_out, index=False, encoding="utf-8")
        print(f"wrote {args.scores_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

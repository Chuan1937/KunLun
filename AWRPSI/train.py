#!/usr/bin/env python
"""Train the AWRPSI boiler-scaling risk model and write the deployable artifact.

Reproducible by construction: every stage is deterministic, the random seed is
fixed in :mod:`awrpsi.config`, and a run reads only the released training data.

    python train.py --data_dir data/data --out models/scaling_risk_model.joblib
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from awrpsi.config import SEED  # noqa: E402
from awrpsi.data import (  # noqa: E402
    attach_features,
    build_window_set,
    load_device_series,
    load_faults,
    truncate_at_first_fault,
)
from awrpsi.features import RollingFeatureExtractor  # noqa: E402
from awrpsi.pipeline import (  # noqa: E402
    DEFAULT_COMPONENTS,
    DEFAULT_FLAG_FRACTION,
    DEFAULT_K,
    HEALTHY_GUARD_ROWS,
    ScalingRiskModel,
    default_columns,
)


def set_determinism(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)  # cuDNN autotune off below
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:  # pragma: no cover - torch is optional at inference time
        pass


def build_training_matrix(data_dir: Path, n_jobs: int):
    train_dir = data_dir / "train"
    faults = load_faults(str(train_dir))
    series = load_device_series(str(train_dir))
    truncated = {d: truncate_at_first_fault(df, faults, d) for d, df in series.items()}
    windows = build_window_set(truncated, faults)
    extractor = RollingFeatureExtractor()
    attach_features(windows, extractor, n_jobs=n_jobs)
    return windows, extractor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data/data", help="folder containing train/ and test/")
    parser.add_argument("--out", default="models/scaling_risk_model.joblib")
    parser.add_argument("--report", default="models/training_report.json")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--n_components", type=int, default=DEFAULT_COMPONENTS)
    parser.add_argument("--flag_fraction", type=float, default=DEFAULT_FLAG_FRACTION)
    parser.add_argument("--n_jobs", type=int, default=0, help="0 = all cores")
    args = parser.parse_args()

    set_determinism()
    started = time.time()

    data_dir = Path(args.data_dir)
    windows, extractor = build_training_matrix(data_dir, args.n_jobs)
    x = windows.feature_matrix
    y = windows.labels
    print(
        f"training windows {x.shape}, positives {int(y.sum())}, "
        f"devices {len(set(windows.devices))} ({time.time() - started:.1f}s)",
        flush=True,
    )

    model = ScalingRiskModel(
        feature_names=list(extractor.feature_names),
        columns=default_columns(extractor.feature_names),
        feature_channel=extractor.feature_channel,
        k=args.k,
        n_components=args.n_components,
        flag_fraction=args.flag_fraction,
    )
    model.metadata.update(
        {
            "seed": SEED,
            "n_features": int(x.shape[1]),
            "n_windows": int(x.shape[0]),
            "n_positive_windows": int(y.sum()),
            "n_faulting_devices": len({d for d, l in zip(windows.devices, y) if l == 1}),
            "healthy_guard_rows": HEALTHY_GUARD_ROWS,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    )
    model.fit(x, y, windows.fault_distance_rows)
    model.save(args.out)
    print(
        f"reference windows {model.metadata['n_reference']} -> {args.out} "
        f"({Path(args.out).stat().st_size / 1e6:.1f} MB, {time.time() - started:.1f}s)",
        flush=True,
    )

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                **model.metadata,
                "k": model.k,
                "n_components": model.n_components,
                "flag_fraction": model.flag_fraction,
                "n_scored_channels": len(model.columns),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

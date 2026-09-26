"""Data loading, fault-label construction and slice materialisation.

Compliance note
---------------
The competition statement forbids using any observation recorded *after* a
fault for model building.  Every device series is therefore hard-truncated at
its own **first** annotated fault, and every training window is required to lie
entirely inside that truncated prefix.  See :func:`truncate_at_first_fault`.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    BASELINE_OFFSET_ROWS,
    FEATURES,
    HORIZON_ROWS,
    TRAIN_STRIDE_ROWS,
    WINDOW_ROWS,
)

FAULT_FILE_CANDIDATES = ("锅炉精准故障时刻.csv",)
TIME_COL = "time"
_SLICE_RE = re.compile(r"^test_(\d+)$")


# ---------------------------------------------------------------------------
# fault annotations
# ---------------------------------------------------------------------------
def load_faults(train_dir: str) -> pd.DataFrame:
    """Read the precise fault-timestamp table.

    The released file is GBK encoded with the columns ``设备`` / ``故障时刻``.
    Several timestamps may be packed into one cell separated by ``、``; they are
    expanded into one row each.  Returns columns ``device`` / ``fault_time``.
    """
    path = None
    for name in FAULT_FILE_CANDIDATES:
        candidate = os.path.join(train_dir, name)
        if os.path.exists(candidate):
            path = candidate
            break
    if path is None:
        matches = [p for p in glob.glob(os.path.join(train_dir, "*.csv")) if "故障" in os.path.basename(p)]
        if not matches:
            raise FileNotFoundError(f"fault annotation table not found under {train_dir}")
        path = matches[0]

    frame = None
    for encoding in ("gbk", "gb18030", "utf-8-sig", "utf-8"):
        try:
            frame = pd.read_csv(path, encoding=encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if frame is None:  # pragma: no cover - defensive
        raise ValueError(f"cannot decode fault table {path}")

    frame = frame.iloc[:, :2]
    frame.columns = ["device", "fault_time"]

    device_col = frame["device"].astype(str).str.strip()
    time_col = (
        frame["fault_time"]
        .astype(str)
        .str.replace("、", ",", regex=False)
        .str.replace(";", ",", regex=False)
        .str.replace("；", ",", regex=False)
    )
    records = []
    for device, raw in zip(device_col, time_col):
        for token in str(raw).split(","):
            token = token.strip()
            if token:
                records.append((device, token))
    out = pd.DataFrame(records, columns=["device", "fault_time"])
    out["fault_time"] = pd.to_datetime(out["fault_time"], errors="coerce")
    return out.dropna(subset=["fault_time"]).sort_values("fault_time").reset_index(drop=True)


def truncate_at_first_fault(
    series: pd.DataFrame, faults: pd.DataFrame, device: str
) -> pd.DataFrame:
    """Drop every sample recorded at/after the device's first fault."""
    own = faults.loc[faults["device"] == device, "fault_time"]
    if own.empty:
        return series
    cutoff = own.min()
    return series.loc[series[TIME_COL] < cutoff].reset_index(drop=True)


# ---------------------------------------------------------------------------
# continuous training series
# ---------------------------------------------------------------------------
def load_device_series(train_dir: str) -> dict[str, pd.DataFrame]:
    """Load ``boiler_XX.csv`` files into ``{device: DataFrame[time, *FEATURES]}``."""
    paths = sorted(glob.glob(os.path.join(train_dir, "**", "boiler_*.csv"), recursive=True))
    if not paths:
        paths = sorted(glob.glob(os.path.join(train_dir, "boiler_*.csv")))
    if not paths:
        raise FileNotFoundError(f"no boiler_*.csv found under {train_dir}")

    out: dict[str, pd.DataFrame] = {}
    for path in paths:
        device = os.path.splitext(os.path.basename(path))[0]
        frame = pd.read_csv(path)
        frame[TIME_COL] = pd.to_datetime(frame[TIME_COL])
        missing = [c for c in FEATURES if c not in frame.columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        frame = frame[[TIME_COL] + FEATURES].sort_values(TIME_COL).reset_index(drop=True)
        out[device] = frame
    return out


# ---------------------------------------------------------------------------
# training windows
# ---------------------------------------------------------------------------
@dataclass
class WindowSet:
    """Materialised training window *index* (features are computed on demand).

    Storing ``n_windows x 1152 x 21`` floats would need several GB, so only the
    ``(device, end_index)`` coordinates and the labels are kept; the feature
    matrix is built per device with :meth:`RollingFeatureExtractor.transform_series`.
    """

    labels: np.ndarray  # (n_windows,) in {0, 1}
    devices: np.ndarray  # (n_windows,) device id
    end_index: np.ndarray  # (n_windows,) index of the last row inside the series
    fault_distance_rows: np.ndarray  # rows from window end to next fault (inf if none)
    series_by_device: dict[str, np.ndarray]  # device -> (n_rows, 21) float32
    feature_matrix: np.ndarray | None = None  # filled in by attach_features
    feature_names: list[str] | None = None

    def __len__(self) -> int:  # pragma: no cover - trivial
        return int(self.labels.shape[0])

    def rows_for(self, device: str) -> np.ndarray:
        return np.flatnonzero(self.devices == device)


def build_window_set(
    series_by_device: dict[str, pd.DataFrame],
    faults: pd.DataFrame,
    stride: int = TRAIN_STRIDE_ROWS,
    window_rows: int = WINDOW_ROWS,
    horizon_rows: int = HORIZON_ROWS,
) -> WindowSet:
    """Slide a ``window_rows`` window over every device prefix.

    Label is 1 when a fault falls in ``(t_end, t_end + horizon]`` and the whole
    window sits before the device's first fault (leak-free by construction).
    """
    labels: list[int] = []
    devices: list[str] = []
    ends: list[int] = []
    dist: list[float] = []
    values_by_device: dict[str, np.ndarray] = {}

    for device, frame in series_by_device.items():
        values = frame[FEATURES].to_numpy(dtype=np.float32)
        times = frame[TIME_COL].to_numpy()
        own = faults.loc[faults["device"] == device, "fault_time"].sort_values().to_numpy()
        if values.shape[0] < window_rows:
            continue

        latest_end = values.shape[0] - 1
        if own.size:
            # never let a window reach into (or past) the first fault
            first_fault_pos = int(np.searchsorted(times, own[0], side="left"))
            latest_end = min(latest_end, first_fault_pos - 1)

        for end in range(window_rows - 1, latest_end + 1, stride):
            if end - (window_rows - 1) < BASELINE_OFFSET_ROWS:
                # keep only windows whose full 96 h of history is present
                continue
            end_time = times[end]
            if own.size:
                nxt = own[own > end_time]
                distance = (nxt[0] - end_time) / np.timedelta64(5, "m") if nxt.size else np.inf
            else:
                distance = np.inf
            labels.append(1 if 0 < distance <= horizon_rows else 0)
            devices.append(device)
            ends.append(end)
            dist.append(float(distance))
        values_by_device[device] = values

    if not labels:
        raise ValueError("no training windows could be built")

    return WindowSet(
        labels=np.asarray(labels, dtype=np.int8),
        devices=np.asarray(devices, dtype=object),
        end_index=np.asarray(ends, dtype=np.int32),
        fault_distance_rows=np.asarray(dist, dtype=np.float64),
        series_by_device=values_by_device,
    )


def attach_features(window_set: WindowSet, extractor, n_jobs: int = 0) -> WindowSet:
    """Compute the feature matrix for every window.

    Devices are independent, so the per-device extraction fans out over
    processes.  The row order of the result always matches
    ``window_set.labels`` because each device's block is written back through
    its own row indices.
    """
    items: list[tuple[np.ndarray, np.ndarray]] = []
    row_blocks: list[np.ndarray] = []
    for device, values in window_set.series_by_device.items():
        rows = window_set.rows_for(device)
        if rows.size == 0:
            continue
        items.append((values, window_set.end_index[rows]))
        row_blocks.append(rows)

    if not items:
        raise ValueError("no windows to featurise")

    chunks = extractor.transform_parallel(items, n_jobs=n_jobs)
    matrix = np.empty((len(window_set), len(extractor.feature_names)), dtype=np.float32)
    for rows, block in zip(row_blocks, np.split(chunks, np.cumsum([len(r) for r in row_blocks])[:-1])):
        matrix[rows] = block
    window_set.feature_matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    window_set.feature_names = list(extractor.feature_names)
    return window_set


# ---------------------------------------------------------------------------
# released test slices
# ---------------------------------------------------------------------------
def load_test_slices(data_dir: str) -> tuple[list[str], np.ndarray]:
    """Load every ``test_XXX.csv`` slice.

    Returns ``(slice_ids, values)`` with ``values`` of shape
    ``(n_slices, n_rows, n_features)``, sorted by slice id.
    """
    search_dirs = [
        os.path.join(data_dir, "test"),
        os.path.join(data_dir, "data", "test"),
        data_dir,
    ]
    paths: list[str] = []
    for directory in search_dirs:
        if os.path.isdir(directory):
            paths = sorted(glob.glob(os.path.join(directory, "test_*.csv")))
            if paths:
                break
    if not paths:
        raise FileNotFoundError(f"no test_*.csv found under {data_dir}")

    ids: list[str] = []
    arrays: list[np.ndarray] = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = [c for c in FEATURES if c not in frame.columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        ids.append(os.path.splitext(os.path.basename(path))[0])
        arrays.append(frame[FEATURES].to_numpy(dtype=np.float32))
    return ids, np.stack(arrays)

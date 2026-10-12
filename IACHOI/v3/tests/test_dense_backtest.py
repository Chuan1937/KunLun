"""Unit tests for the R8 dense-regime A-like backtest helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.dense_regime_backtest import (agew30_values, metrics, mode30_values,
                                      persistence_values, window_for)


def _labels():
    rows = []
    dates = pd.date_range("2026-01-01", "2026-02-28")
    for d in dates:
        for g, m, v in (("G1", "A", 1), ("G1", "B", 20), ("G2", "A", 3)):
            rows.append(dict(WELL_GROUP_NAME=g, PROD_INDICATOR=m,
                             PROD_DATE=d, OPTIMAL_LAG_DAYS=v))
    return pd.DataFrame(rows)


def test_window_for_primary_origin_is_46_days():
    labels = _labels()
    w = window_for(labels, "2026-01-13")
    assert (w.PROD_DATE.min() - pd.Timestamp("2026-01-13")).days == 1
    assert (w.PROD_DATE.max() - pd.Timestamp("2026-01-13")).days == 46


def test_persistence_and_mode_values():
    labels = _labels()
    w = window_for(labels, "2026-01-13")
    p = persistence_values(labels, "2026-01-13", w)
    assert set(np.round(p).tolist()) == {1, 20, 3}
    m = mode30_values(labels, "2026-01-13", w)
    assert set(np.round(m).tolist()) == {1, 20, 3}
    a = agew30_values(labels, "2026-01-13", w)
    assert set(np.round(a).tolist()) == {1, 20, 3}


def test_metrics_lead_buckets_and_short_rate():
    y = np.array([1, 1, 10, 10, 20, 20])
    values = np.array([1, 1, 10, 4, 4, 4])
    dates = pd.to_datetime(["2026-01-14", "2026-01-20", "2026-01-25",
                            "2026-02-01", "2026-02-10", "2026-02-20"])
    inds = np.array(["A", "A", "A", "B", "B", "B"])
    met = metrics(y, values, "2026-01-13", dates, inds)
    assert met["rows"] == 6
    assert met["short_rate"] == round(2 / 6, 4)
    assert "1-7d" in met["per_lead_segment_accuracy"]
    assert set(met["per_indicator_segment_accuracy"]) == {"A", "B"}
    assert 0 <= met["segment_accuracy"] <= 1

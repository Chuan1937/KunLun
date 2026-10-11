"""Unit tests for the label-definition search helpers (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.lag_definition_search import rolling_corr_lags, score_predictions


def test_rolling_corr_lags_recovers_known_lag():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2025-01-01", periods=300, freq="D")
    v = pd.Series(rng.normal(size=300).cumsum(), index=idx)
    p = v.shift(5)
    corr = rolling_corr_lags(v, p, window=90, center=False)
    last = corr.iloc[-1].to_numpy(float)
    assert int(np.nanargmax(last)) == 5


def test_score_predictions_ignores_invalid():
    y = np.array([1, 2, 10, 10])
    pred = np.array([1, -1, 10, 1])
    out = score_predictions(y, pred)
    assert out["rows"] == 3
    assert out["segment_accuracy"] == round(2 / 3, 4)
    assert out["exact"] == round(2 / 3, 4)

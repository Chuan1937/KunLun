"""Unit tests for the R13 regime-shift diagnostics and adapt probe."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.regime_adapt_probe import regime_weights
from v3.regime_shift_diagnostics import (_ece, common_series, fe_logistic,
                                         paired_rates)


def _labels(rows):
    return pd.DataFrame(rows, columns=["WELL_GROUP_NAME", "PROD_INDICATOR",
                                       "PROD_DATE", "OPTIMAL_LAG_DAYS"])


def _era_labels(short_shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in ("G1", "G2"):
        for m in ("WATER_CUT", "WH_TEMP"):
            for i in range(40):
                d = pd.Timestamp("2025-07-01") + pd.Timedelta(days=i)
                v = 1 if rng.random() < 0.5 else 10
                rows.append((g, m, d, v))
            for i in range(40):
                d = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
                v = 1 if rng.random() < 0.5 + short_shift else 10
                rows.append((g, m, d, v))
    return _labels(rows)


def test_common_series_filters_sparse():
    lab = _era_labels()
    keys = common_series(lab, min_n=10)
    assert len(keys) == 4


def test_paired_rates_detects_shift():
    lab = _era_labels(short_shift=0.45, seed=2)
    keys = common_series(lab, min_n=10)
    out = paired_rates(lab, keys, draws=50)
    assert out["mean_delta"] > 0.2
    assert out["frac_positive"] == 1.0


def test_fe_logistic_runs_and_signs():
    lab = _era_labels(short_shift=0.45, seed=3)
    keys = common_series(lab, min_n=10)
    out = fe_logistic(lab, keys, draws=5)
    assert out["era_coef"] > 0
    assert out["p_randomisation_two_sided"] is not None


def test_ece_perfect_and_worst():
    y = np.array([0, 0, 1, 1])
    assert _ece(y, np.array([0.0, 0.0, 1.0, 1.0])) < 1e-9
    # over-confident constant predictions on unbalanced labels
    assert _ece(np.array([0, 0, 0, 1]), np.array([0.9] * 4)) > 0.4


def test_regime_weights_shapes_and_ordering():
    q = pd.DataFrame(dict(
        PROD_DATE=pd.to_datetime(["2025-06-01", "2025-12-01",
                                  "2026-01-05", "2026-01-12"])))
    assert regime_weights(q, "all") is None
    d = regime_weights(q, "dense_only")
    assert d.tolist() == [0.0, 0.0, 1.0, 1.0]
    w = regime_weights(q, "w3_2026")
    assert w.tolist() == [1.0, 1.0, 3.0, 3.0]
    hl = regime_weights(q, "hl30")
    assert hl[3] > hl[0]  # recency weighting favours the newest rows
    assert hl[3] > 0.9 and np.isfinite(hl).all()

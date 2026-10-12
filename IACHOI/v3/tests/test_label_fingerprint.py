"""Unit tests for the R10 P0 label-fingerprint audit (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.label_fingerprint import (_match_stats, _series_sequences,
                                  candidate_lag_series, indicator_ordering,
                                  run_nulls, value_fingerprint)


def _labels(rows):
    return pd.DataFrame(rows, columns=["WELL_GROUP_NAME", "PROD_INDICATOR",
                                       "PROD_DATE", "OPTIMAL_LAG_DAYS"])


def test_candidate_lag_recovers_known_delay():
    dates = pd.date_range("2025-01-01", periods=300, freq="D")
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=300), index=dates)
    tau_star = 7
    y = x.shift(tau_star)
    cand = candidate_lag_series(x, y, [dates[250], dates[260]], window=60)
    assert len(cand) == 2
    assert all(c["lag"] == tau_star for c in cand.values())


def test_candidate_lag_handles_insufficient_history():
    dates = pd.date_range("2025-01-01", periods=300, freq="D")
    x = pd.Series(np.arange(300.0), index=dates)
    y = x.shift(5)
    cand = candidate_lag_series(x, y, [dates[10]], window=60)
    assert cand == {}


def test_match_stats_basic():
    y = np.array([0, 1, 2, 3, 10, 20, 44, 45])
    h = np.array([0, 1, 2, 4, 11, 21, 44, 45], dtype=float)
    met = _match_stats(y, h)
    assert met["n"] == 8
    assert met["exact"] == 0.625
    assert met["within1"] == 1.0
    assert met["short_agreement"] == 0.875
    h2 = np.array([np.nan] * 4 + list(h[4:]))
    met2 = _match_stats(y, h2)
    assert met2["n"] == 4


def test_cyclic_shift_preserves_value_multiset():
    seq = np.array([0, 0, 1, 2, 5, 5, 5, 20])
    rolled = np.roll(seq, 3)
    assert sorted(rolled.tolist()) == sorted(seq.tolist())


def test_run_nulls_smoke_and_semimarkov_lengths():
    lab = _labels([("G1", "WATER_CUT", pd.Timestamp("2026-01-01")
                    + pd.Timedelta(days=i), (i // 3) % 4)
                   for i in range(30)])
    seqs = _series_sequences(lab)
    assert ("G1", "WATER_CUT") in seqs
    out = run_nulls(seqs, draws=5)
    assert out["observed"]["n_series"] == 1
    assert "p_cyclic_repeat" in out


def test_value_fingerprint_dead_zone():
    rows = []
    for i, v in enumerate([0, 1, 2, 3, 6, 6, 20, 44]):
        rows.append(("G1", "LIQ_PROD_DAILY",
                     pd.Timestamp("2026-01-01") + pd.Timedelta(days=i), v))
    lab = _labels(rows)
    out = value_fingerprint(lab)
    assert out["dense"]["mass6"] == 2
    assert out["dense"]["mass44"] == 1
    assert out["dense"]["dead_zone_4_8"] == 0


def test_indicator_ordering_counts_lead_direction():
    base = pd.Timestamp("2026-01-05")
    rows = []
    # A switches on day 0, B on day 2 -> A leads B (within 3d)
    for day, v in ((0, 0), (1, 0), (2, 0), (3, 5), (4, 5)):
        rows.append(("G1", "LIQ_PROD_DAILY", base + pd.Timedelta(days=day), v))
    for day, v in ((0, 5), (1, 5), (2, 0), (3, 0), (4, 0)):
        rows.append(("G1", "OIL_PROD_DAILY", base + pd.Timedelta(days=day), v))
    lab = _labels(rows)
    out = indicator_ordering(lab, draws=5)
    assert out["pairs_within_3d"] == 1
    assert out["lead_matrix"]["LIQ_PROD_DAILY"]["OIL_PROD_DAILY"] == 1
    assert out["lead_matrix"]["OIL_PROD_DAILY"]["LIQ_PROD_DAILY"] == 0

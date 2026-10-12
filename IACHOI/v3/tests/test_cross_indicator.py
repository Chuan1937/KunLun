"""Unit tests for cross-indicator feature computation (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.cross_indicator_probe import PROD_METRICS, cross_features


def _ds(n=200):
    dates = pd.date_range("2025-01-01", periods=n)
    inj = pd.DataFrame({"WELL_GROUP_NAME": "G1", "PROD_DATE": dates,
                        "INJ_VOL_DAILY": np.arange(n, dtype=float),
                        "INJ_LIQ_DAILY": np.arange(n, dtype=float),
                        "WH_TEMP": np.full(n, 300.0),
                        "STEAM_INJ_PRES": np.full(n, 10.0)})
    parts = []
    for i, m in enumerate(PROD_METRICS):
        parts.append(pd.DataFrame({
            "WELL_GROUP_NAME": "G1", "PROD_DATE": dates,
            m: np.arange(n, dtype=float) * (i + 1)}))
    return {"inj": inj, "prod": pd.concat(parts, ignore_index=True)}


def test_cross_features_cover_all_metrics():
    ds = _ds()
    q = pd.DataFrame({"WELL_GROUP_NAME": ["G1"],
                      "PROD_INDICATOR": ["LIQ_PROD_DAILY"],
                      "origin": [pd.Timestamp("2025-06-01")]})
    f = cross_features(ds, q)
    assert f.shape == (1, 5 * 7)
    assert any(c.startswith("x_LIQ_PROD_DAILY_") for c in f.columns)
    assert any(c.startswith("x_OIL_PROD_DAILY_") for c in f.columns)
    assert np.isfinite(f.to_numpy(float)).all()


def test_cross_features_are_causal():
    ds = _ds()
    q = pd.DataFrame({"WELL_GROUP_NAME": ["G1"],
                      "PROD_INDICATOR": ["WATER_CUT"],
                      "origin": [pd.Timestamp("2025-06-01")]})
    f = cross_features(ds, q)
    ds2 = {k: (v[v.PROD_DATE <= "2025-06-01"] if k in ("inj", "prod") else v)
           for k, v in ds.items()}
    f2 = cross_features(ds2, q)
    np.testing.assert_allclose(f.to_numpy(float), f2.to_numpy(float),
                               equal_nan=True)

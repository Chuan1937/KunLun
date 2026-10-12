"""Unit tests for the R12-A label-program audit (synthetic)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v3.label_program_audit import (_transition_frame, codebook_audit, strict,
                                    sync_audit)


def _labels(rows):
    return pd.DataFrame(rows, columns=["WELL_GROUP_NAME", "PROD_INDICATOR",
                                       "PROD_DATE", "OPTIMAL_LAG_DAYS"])


def test_strict_json_handles_nan_and_inf():
    obj = {"a": float("nan"), "b": [1.0, np.inf, -np.inf],
           "c": {"d": np.float64(2.5)}, "e": np.int64(3)}
    out = strict(obj)
    text = json.dumps(out, allow_nan=False)
    parsed = json.loads(text)
    assert parsed["a"] is None
    assert parsed["b"] == [1.0, None, None]
    assert parsed["c"]["d"] == 2.5
    assert parsed["e"] == 3


def test_transition_frame_only_adjacent_days():
    rows = []
    # consecutive pair at d0->d1, then a gap d1->d4 (must be skipped)
    for i, v in ((0, 2), (1, 3), (4, 3)):
        rows.append(("G1", "WATER_CUT",
                     pd.Timestamp("2026-01-01") + pd.Timedelta(days=i), v))
    df = _transition_frame(_labels(rows), {})
    assert len(df) == 1
    assert df.iloc[0].y_prev == 2 and df.iloc[0].y_next == 3
    assert df.iloc[0].is_update == 1
    assert df.iloc[0].dy == 1


def test_codebook_audit_detects_gap_and_six():
    rows = []
    vals = [0, 1, 2, 3, 6, 6, 6, 20, 44, 45]
    for i, v in enumerate(vals):
        rows.append(("G1", "LIQ_PROD_DAILY",
                     pd.Timestamp("2026-01-01") + pd.Timedelta(days=i), v))
    out = codebook_audit(_labels(rows))
    assert out["dense"]["mass6"] == 3
    assert out["dense"]["gap_4_5_7_8"] == 0
    assert out["dense"]["mass44"] == 1 and out["dense"]["mass45"] == 1


def test_sync_audit_smoke():
    rows = []
    for g in ("G1", "G2"):
        for i, v in enumerate([1, 1, 1, 2, 2, 2]):
            rows.append((g, "WATER_CUT",
                         pd.Timestamp("2026-01-01") + pd.Timedelta(days=i),
                         v))
    out = sync_audit(_labels(rows))
    assert "dense" in out
    assert out["dense"]["update_events"] >= 2
    assert out["dense"]["mean_per_day"] > 0

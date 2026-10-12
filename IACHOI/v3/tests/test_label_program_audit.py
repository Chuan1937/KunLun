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


def _tseries(values, start="2026-01-01"):
    rows = []
    for i, v in enumerate(values):
        rows.append(("G1", "WATER_CUT",
                     pd.Timestamp(start) + pd.Timedelta(days=i), v))
    return _labels(rows)


def test_transition_frame_no_same_day_leakage():
    """Two histories identical except the current-day label must produce the
    same X features for that day (no same-day y_next leakage)."""
    base = _tseries([2, 2, 2, 5, 5, 5])
    alt = _tseries([2, 2, 2, 7, 5, 5])
    fb = _transition_frame(base, {})
    fa = _transition_frame(alt, {})
    day3 = pd.Timestamp("2026-01-01") + pd.Timedelta(days=3)
    rb = fb[fb.date == day3].iloc[0]
    ra = fa[fa.date == day3].iloc[0]
    exclude = {"y_next", "dy", "is_update"}
    for col in fb.columns:
        if col in exclude:
            continue
        same = (rb[col] == ra[col]) or (pd.isna(rb[col]) and pd.isna(ra[col]))
        assert same, f"feature {col} leaks the same-day label"
    # and the leaky dwell value must never be 0 on an update row
    upd = fb[fb.is_update == 1]
    assert len(upd) and (upd.dwell_since_update == 0).mean() == 0


def test_update_day_dwell_uses_only_past_updates():
    lab = _tseries([2, 2, 5, 5, 5, 5])
    df = _transition_frame(lab, {})
    d = pd.Timestamp("2026-01-01")
    row_update = df[df.date == d + pd.Timedelta(days=2)].iloc[0]
    assert row_update.is_update == 1
    assert row_update.dwell_since_update == 999  # no *past* update yet
    row_after = df[df.date == d + pd.Timedelta(days=3)].iloc[0]
    assert row_after.dwell_since_update == 1     # one day since the update


def test_gate_opens_and_closes_on_counterfactual_samples():
    """A synthetic gate that reacts to dwell must open/close in rollout."""
    from sklearn.linear_model import LogisticRegression
    from v3.quantized_program_search import GATE_FEATURES, rollout
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({f: 0.0 for f in GATE_FEATURES}, index=range(n))
    X["dwell_pred"] = rng.integers(0, 60, size=n).astype(float)
    X["state"] = 2.0
    y = (X["dwell_pred"] < 3).astype(int)
    lr = LogisticRegression(max_iter=300).fit(X, y)
    # counterfactual: same row, different dwell -> different gate decision
    row_low = {f: 0.0 for f in GATE_FEATURES}
    row_low["dwell_pred"] = 0.0
    row_high = dict(row_low, dwell_pred=59.0)
    p_low = lr.predict_proba(pd.DataFrame([row_low]))[0, 1]
    p_high = lr.predict_proba(pd.DataFrame([row_high]))[0, 1]
    assert p_low > p_high
    # history with a recent observed update (dwell resets near the origin)
    lab = _tseries([2, 2, 2, 5, 2, 2, 2, 2, 2, 2])
    out = rollout(lab, {}, "2026-01-04", "2026-01-10", lr,
                  {("WATER_CUT", True): 1}, 0.5,
                  impute={f: 0.0 for f in GATE_FEATURES})
    assert out.opened.nunique() == 2  # both states occur in the rollout

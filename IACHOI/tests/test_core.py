"""Unit checks for scoring, temporal isolation and conditional decisions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scoring import (official_score, decision, threshold_decision,
                     select_threshold_decision)
from features import (attach_history, make_scenes, add_event_signals,
                      add_field_signals, add_cross_label_features, build_signals)


def test_perfect_score():
    got = official_score(np.array([0, 1, 4, 45]), np.array([0, 1, 4, 45]))
    assert got["score"] == pytest.approx(100.0)
    assert got["segment_accuracy"] == 1.0
    assert got["short_mae"] == 0


def test_short_segment_penalty():
    got = official_score(np.array([0, 4]), np.array([1, 4]))
    assert got["score"] == pytest.approx(91.0)


def test_integer_output():
    p = decision(np.array([.1, .9]), np.array([2., 2.]),
                 np.array([30., 30.]), [.25, .25, .25, .25])
    assert p.shape == (2,)
    assert np.issubdtype(p.dtype, np.integer)
    assert ((p >= 0) & (p <= 45)).all()


def test_future_label_isolation():
    labels = pd.DataFrame([
        dict(WELL_GROUP_NAME="G", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-03-01"), OPTIMAL_LAG_DAYS=2),
        dict(WELL_GROUP_NAME="G", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-04-10"), OPTIMAL_LAG_DAYS=40),
    ])
    q = pd.DataFrame([dict(WELL_GROUP_NAME="G", PROD_INDICATOR="OIL_PROD_DAILY",
                           PROD_DATE=pd.Timestamp("2025-04-15"),
                           origin=pd.Timestamp("2025-03-31"))])
    got = attach_history(q, labels)
    assert got.hist_last.iloc[0] == 2
    assert got.hist_n.iloc[0] == 1
    assert got.forecast_day.iloc[0] == 15


def test_scene_has_only_future_targets():
    labels = pd.DataFrame([
        dict(WELL_GROUP_NAME="G", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-04-01") + pd.Timedelta(days=i),
             OPTIMAL_LAG_DAYS=i % 46)
        for i in range(12)
    ])
    scenes = make_scenes(labels, ["2025-04-05"], horizon=3)
    assert len(scenes) == 3
    assert (scenes.PROD_DATE > scenes.origin).all()


def test_threshold_decision_integer_range():
    p = np.array([0.1, 0.4, 0.8, 0.9])
    s = np.array([1.2, 2.6, 0.4, 3.0])
    pred = threshold_decision(p, s, thr=0.5, long_value=6)
    assert pred.tolist() == [6, 6, 0, 3]
    assert ((pred >= 0) & (pred <= 45)).all()


def test_select_threshold_decision_returns_valid_config():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 46, size=400)
    short_true = y <= 3
    # a noisy but informative score
    p = np.clip(0.5 + 0.35 * (short_true * 2 - 1) + rng.normal(0, 0.2, 400), 0.01, 0.99)
    s = np.clip(y + rng.normal(0, 0.6, 400), 0, 3)
    out = select_threshold_decision(y, p, s)
    assert 0.15 <= out["threshold"] <= 0.75
    assert out["long_value"] in (4, 6, 8, 12)
    assert out["validation_score"]["score"] > official_score(y, np.ones(len(y), int))["score"]
    pred = threshold_decision(p, s, out["threshold"], out["long_value"])
    assert np.allclose(official_score(y, pred)["score"], out["validation_score"]["score"])


def _tiny_dataset():
    """Synthetic frame for causal checks: one group, one injector, one producer."""
    dates = pd.date_range("2025-03-01", "2025-04-30", freq="D")
    inj = pd.DataFrame({
        "WELL_NAME": "I1", "WELL_GROUP_NAME": "G1", "PROD_DATE": dates,
        "INJ_VOL_DAILY": np.r_[np.full(10, 100.0), np.zeros(20), np.full(len(dates) - 30, 50.0)],
        "INJ_LIQ_DAILY": np.nan, "WH_TEMP": 300.0, "STEAM_INJ_PRES": 4.0,
    })
    prod = pd.DataFrame({
        "WELL_NAME": "P1", "WELL_GROUP_NAME": "G1", "PROD_DATE": dates,
        "LIQ_PROD_DAILY": 10.0, "OIL_PROD_DAILY": 5.0, "WATER_CUT": 50.0,
        "WH_TEMP": 80.0, "MAX_TUBING_PRES": 3.0,
    })
    labels = pd.DataFrame([
        dict(WELL_GROUP_NAME="G1", PROD_INDICATOR=ind, PROD_DATE=d,
             OPTIMAL_LAG_DAYS=2)
        for ind in ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
                    "MAX_TUBING_PRES"]
        for d in pd.date_range("2025-03-01", "2025-04-19", freq="D")
    ])
    return dict(inj=inj, prod=prod, info=pd.DataFrame({"WELL_GROUP_NAME": ["G1"]}),
                labels=labels.sort_values("PROD_DATE").reset_index(drop=True),
                target_raw=None)


def test_event_signals_are_causal():
    ds = _tiny_dataset()
    base = build_signals(ds)
    sig = add_event_signals(ds, base)
    sig = add_field_signals(ds, sig)
    d1 = pd.Timestamp("2025-03-11")   # first quiet day after injection stops
    dmid = pd.Timestamp("2025-03-20")  # mid-quiet: 10 days since last injection
    d2 = pd.Timestamp("2025-04-02")   # injection restarted on 03-31
    row1 = sig[(sig.WELL_GROUP_NAME == "G1") & (sig.PROD_DATE == d1) &
               (sig.PROD_INDICATOR == "OIL_PROD_DAILY")].iloc[0]
    rowm = sig[(sig.WELL_GROUP_NAME == "G1") & (sig.PROD_DATE == dmid) &
               (sig.PROD_INDICATOR == "OIL_PROD_DAILY")].iloc[0]
    row2 = sig[(sig.WELL_GROUP_NAME == "G1") & (sig.PROD_DATE == d2) &
               (sig.PROD_INDICATOR == "OIL_PROD_DAILY")].iloc[0]
    assert row1["x_days_since_inj"] == 1
    assert rowm["x_days_since_inj"] == 10
    assert row2["x_days_since_inj"] == 0  # active today
    assert row1["x_inj_active"] == 0 and row2["x_inj_active"] == 1
    # 30-day injection-day count must not jump due to future injections
    assert row1["x_inj_days_30"] == 10
    assert "x_field_share_30" in sig.columns


def test_cross_label_features_use_only_origin_history():
    labels = pd.DataFrame([
        dict(WELL_GROUP_NAME="G1", PROD_INDICATOR=ind, PROD_DATE=pd.Timestamp("2025-03-01"),
             OPTIMAL_LAG_DAYS=1 if ind == "OIL_PROD_DAILY" else 40)
        for ind in ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
                    "MAX_TUBING_PRES"]
    ])
    q = pd.DataFrame([
        dict(WELL_GROUP_NAME="G1", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-03-10"), origin=pd.Timestamp("2025-03-05"))
    ])
    x = pd.DataFrame(index=[0])
    got = add_cross_label_features(x, q, labels)
    assert got.loc[0, "xc_hist_last_mean"] == pytest.approx((1 + 40 * 4) / 5)
    assert got.loc[0, "xc_hist_last_max"] == 40
    assert got.loc[0, "xc_hist_last_own_gap"] == pytest.approx(1 - (1 + 40 * 4) / 5)

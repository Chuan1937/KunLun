"""Unit checks for scoring, temporal isolation and conditional decisions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scoring import official_score, decision
from features import attach_history, make_scenes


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

"""Unit tests for the R12-B constrained program search (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.quantized_program_search import (evaluate, rollout,
                                         teacher_forced_oracle_diagnostic)


class _AlwaysOpenGate:
    def predict_proba(self, x):
        return np.column_stack([np.zeros(len(x)), np.ones(len(x))])


class _AlwaysClosedGate:
    def predict_proba(self, x):
        return np.column_stack([np.ones(len(x)), np.zeros(len(x))])


def _labels():
    rows = []
    for i, v in enumerate([2, 2, 2, 3, 3, 3, 4, 4]):
        rows.append(("G1", "WATER_CUT",
                     pd.Timestamp("2026-01-01") + pd.Timedelta(days=i), v))
    return pd.DataFrame(rows, columns=["WELL_GROUP_NAME", "PROD_INDICATOR",
                                       "PROD_DATE", "OPTIMAL_LAG_DAYS"])


def test_rollout_closed_gate_is_persistence():
    lab = _labels()
    out = rollout(lab, {}, "2026-01-03", "2026-01-08", _AlwaysClosedGate(),
                  {}, 0.5, impute={})
    assert len(out) == 5
    assert (out.yhat == 2).all()  # state frozen at the last label <= origin


def test_rollout_open_gate_applies_mode_step():
    lab = _labels()
    out = rollout(lab, {}, "2026-01-03", "2026-01-08", _AlwaysOpenGate(),
                  {("WATER_CUT", True): 1, ("WATER_CUT", False): 1}, 0.5,
                  impute={})
    # state starts at 2 (<= origin), then +1 every day
    assert out.yhat.tolist() == [3, 4, 5, 6, 7]
    # short/long modes are separate: a long-state step of 0 freezes the state
    out2 = rollout(lab, {}, "2026-01-03", "2026-01-08", _AlwaysOpenGate(),
                   {("WATER_CUT", True): 1}, 0.5, impute={})
    assert out2.yhat.tolist() == [3, 4, 4, 4, 4]


def test_oracle_diagnostic_bounds_persistence():
    lab = _labels()
    ceil = teacher_forced_oracle_diagnostic(lab, "2026-01-03", "2026-01-08")
    assert ceil["update_rows"] == 2
    assert 0 <= ceil["score"] <= 100
    assert "WATER_CUT" in ceil["best_constants"]


def test_evaluate_runs():
    y = np.array([0, 1, 2, 10, 20, 45])
    yhat = np.array([0, 1, 4, 4, 4, 45])
    out = evaluate(y, yhat, pd.to_datetime(["2026-02-01"] * 6),
                   ["WATER_CUT"] * 6, "2026-01-13")
    assert out["rows"] == 6
    assert 0 <= out["score"] <= 100

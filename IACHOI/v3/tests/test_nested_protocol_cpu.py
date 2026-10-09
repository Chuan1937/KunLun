"""Protocol tests for ``v3.nested_backtest`` (no private competition data).

The point of these tests is the *protocol*: outer labels may influence the
outer score only; inner selection must be reproducible when outer labels
change; fold geometry must make dates and sample keys disjoint.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.nested_protocol_cpu import (FOLDS, BASELINE, config_key, key_to_config,
                                group_halves, half_mask, select_config,
                                run_fold_core, training_queries, scene_audit)


# ---------------------------------------------------------------- geometry
@pytest.mark.parametrize("family", list(FOLDS))
def test_fold_geometry_is_adjacent_and_disjoint(family):
    folds = FOLDS[family]
    spans = []
    for f in folds:
        inner = pd.Timestamp(f["inner"])
        outer = pd.Timestamp(f["outer"])
        assert outer == inner + pd.Timedelta(days=family)
        spans.append((outer, outer + pd.Timedelta(days=family)))
    # outer windows inside one family never overlap
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            a0, a1 = spans[i]
            b0, b1 = spans[j]
            assert a1 <= b0 or b1 <= a0


def test_config_key_roundtrip():
    assert config_key(0, 0) == BASELINE
    assert config_key(0.3, 2) == "a0.3_r2"
    assert key_to_config("a0.1_r1") == dict(alpha=0.1, rounds=1)
    assert key_to_config(BASELINE) == dict(alpha=0.0, rounds=0)


# ------------------------------------------------------- scene consistency
def _synthetic_labels(periods=400, groups=("A", "B")):
    dates = pd.date_range("2025-01-01", periods=periods, freq="D")
    rows = []
    for g in groups:
        for d in dates:
            rows.append(dict(WELL_GROUP_NAME=g, PROD_INDICATOR="OIL_PROD_DAILY",
                             PROD_DATE=d, OPTIMAL_LAG_DAYS=int(d.day % 46)))
    return pd.DataFrame(rows)


def test_scene_origins_are_consistent_and_do_not_leak_future():
    labels = _synthetic_labels()
    cutoff = pd.Timestamp("2025-09-01")
    q = training_queries(labels, cutoff, horizon=92, max_rows=100000)
    lead = (q.PROD_DATE - q["origin"]).dt.days
    assert (lead > 0).all() and (lead <= 92).all()
    assert (q.PROD_DATE <= cutoff).all()
    audit = scene_audit(labels, cutoff, 92, 100000)
    assert all(r["all_after_origin"] and r["all_within_horizon"]
               and r["all_within_cutoff"] for r in audit)
    # labels after the cutoff cannot change the training scenes
    mutated = labels.copy()
    after = mutated.PROD_DATE > cutoff
    mutated.loc[after, "OPTIMAL_LAG_DAYS"] = 45
    q2 = training_queries(mutated, cutoff, horizon=92, max_rows=100000)
    pd.testing.assert_frame_equal(q, q2)


# ------------------------------------------------------ selection protocol
def test_select_config_prefers_higher_inner_score_and_tie_break():
    y = np.array([0, 0, 1, 2, 30, 30, 40, 40])
    good = (np.array([0.9, 0.9, 0.8, 0.7, 0.1, 0.1, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0, 2.0, 30.0, 30.0, 40.0, 40.0]))
    bad = (np.array([0.1] * 8), np.array([4.0] * 8))
    preds = {BASELINE: good, "a0.3_r2": bad}
    best, table = select_config(preds, y)
    assert best == BASELINE and table[BASELINE]["score"] > table["a0.3_r2"]["score"]
    # identical configs: the first inserted (simplest) wins
    best2, _ = select_config({BASELINE: good, "a0.1_r1": good}, y)
    assert best2 == BASELINE


def test_select_config_honours_the_mask():
    y = np.array([0, 0, 30, 30, 30])
    preds = {BASELINE: (np.array([0.9, 0.9, 0.1, 0.0, 0.0]),
                        np.array([0.0, 0.0, 30.0, 40.0, 40.0]))}
    mask = np.array([True, True, False, False, False])
    _, table = select_config(preds, y, mask=mask)
    assert table[BASELINE]["n"] == 2


def test_group_halves_partition_and_masks_disjoint():
    groups = ["g1", "g2", "g1", "g3", "g4", "g5"]
    lookup = group_halves(groups)
    assert set(lookup.values()) == {0, 1}
    m1 = half_mask(groups, lookup, 1)
    m0 = half_mask(groups, lookup, 0)
    assert not (m1 & m0).any()
    assert (m1 | m0).all()


# ------------------------------------------------------- no-leakage driver
class _FakeLearners:
    """Deterministic stand-in for the XGBoost ensemble."""

    def fit(self, x, y, weight=None):
        y = np.asarray(y, float)
        return dict(mean=float(y.mean()), frac=float((y <= 3).mean()))

    def predict(self, model, x):
        n = len(x)
        p = np.clip(np.full(n, model["frac"]), 0.001, 0.999)
        s = np.clip(np.full(n, model["mean"]), 0, 3)
        l = np.full(n, 4.0)
        return p, s, l


def _fold_arrays(seed, n_in=160, n_out=80, n_groups=6):
    rng = np.random.default_rng(seed)
    groups = [f"g{i % n_groups}" for i in range(max(n_in, n_out))]

    def frame(n, rng):
        return pd.DataFrame({"f0": rng.normal(size=n),
                             "f1": rng.normal(size=n)})

    yin = rng.integers(0, 46, size=n_in)
    yout = rng.integers(0, 46, size=n_out)
    return dict(xt_i=frame(n_in, rng), y_i=yin, xin=frame(n_in, rng), yin=yin,
                gin=groups[:n_in], xt_o=frame(n_out, rng), y_o=yout,
                xout=frame(n_out, rng), yout=yout, gout=groups[:n_out])


def test_run_fold_core_selection_is_independent_of_outer_labels():
    arr = _fold_arrays(seed=0)
    learners = _FakeLearners()
    a = run_fold_core(learners=learners, **arr)
    changed = dict(arr)
    changed["yout"] = (arr["yout"] + 1) % 46  # outer labels only
    b = run_fold_core(learners=learners, **changed)
    # every choice is identical
    assert a["selected_time"]["key"] == b["selected_time"]["key"]
    assert a["selected_time"]["threshold"] == b["selected_time"]["threshold"]
    assert a["selected_group"] == b["selected_group"]
    assert a["inner_table"] == b["inner_table"]
    # only the outer scores change
    assert a["outer"]["baseline_all"] != b["outer"]["baseline_all"]
    # group-holdout: selection half and evaluation half are disjoint rows
    assert a["n_inner_selection_half"] > 0
    assert a["n_outer_holdout_half"] > 0


def test_run_fold_core_group_selection_uses_only_selection_half():
    """Mutating labels of the EVALUATION half must not change any choice."""
    arr = _fold_arrays(seed=3, n_out=120)
    learners = _FakeLearners()
    a = run_fold_core(learners=learners, **arr)
    lookup = group_halves(list(arr["gin"]) + list(arr["gout"]))
    eval_half = half_mask(arr["gout"], lookup, 0)
    changed = dict(arr)
    yout = arr["yout"].copy()
    yout[eval_half] = (yout[eval_half] + 7) % 46
    changed["yout"] = yout
    b = run_fold_core(learners=learners, **changed)
    assert a["selected_time"]["key"] == b["selected_time"]["key"]
    assert a["selected_group"]["key"] == b["selected_group"]["key"]
    assert a["inner_table"] == b["inner_table"]
    assert a["outer"]["selected_group_holdout"] != b["outer"]["selected_group_holdout"]

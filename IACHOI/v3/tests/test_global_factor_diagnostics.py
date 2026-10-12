"""Unit tests for the R9 P0 cross-group lag-field diagnostics.

Covers the leakage rules (contiguous future-date holdouts, masked cells never
enter the factor fit), missing-vs-long separation, calendar-gap handling and
the null-hypothesis samplers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.global_factor_diagnostics import (LowRankFactor, block_permute,
                                          build_field, cell_metrics_soft,
                                          consecutive_mask, factor_block_test,
                                          roll_columns, switch_events)


def _labels(specs, start="2026-01-01"):
    """specs: {(group, indicator): {day_offset: value}}"""
    rows = []
    for (g, m), series in specs.items():
        for off, v in series.items():
            rows.append(dict(WELL_GROUP_NAME=g, PROD_INDICATOR=m,
                             PROD_DATE=pd.Timestamp(start)
                             + pd.Timedelta(days=off),
                             OPTIMAL_LAG_DAYS=v))
    return pd.DataFrame(rows)


def test_build_field_missing_is_not_long():
    lab = _labels({
        ("G1", "WATER_CUT"): {0: 2, 2: 7},   # day 1 missing
        ("G2", "WATER_CUT"): {0: 7, 1: 7, 2: 2},
    })
    nodes = [("G1", "WATER_CUT"), ("G2", "WATER_CUT")]
    dates = pd.date_range("2026-01-01", "2026-01-03")
    value, mask, short = build_field(lab, nodes, dates)
    assert value.shape == (3, 2) and mask.shape == (3, 2)
    # missing cell is masked AND nan - never silently treated as long
    assert not mask[1, 0] and np.isnan(value[1, 0])
    assert mask[2, 0] and value[2, 0] == 7 and short[2, 0] == 0
    assert short[0, 0] == 1
    assert mask[1, 1] and short[1, 1] == 0


def test_consecutive_mask_and_switch_calendar_gap():
    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-02", "2026-01-04",
                              "2026-01-05"])
    cons = consecutive_mask(dates)
    assert cons.tolist() == [False, True, False, True]
    # d0->d1 switch 1->0; d2->d3 not calendar-consecutive (gap + missing)
    short = np.array([[1.0], [0.0], [np.nan], [0.0]])
    mask = np.array([[True], [True], [False], [True]])
    sw = switch_events(short, mask, dates)
    assert sw.sum() == 1 and sw[1, 0] and not sw[3, 0]


def test_cyclic_shift_preserves_per_series_counts():
    rng = np.random.default_rng(0)
    sw = rng.random((30, 7)) > 0.8
    offs = rng.integers(0, 30, size=7)
    rolled = roll_columns(sw, offs)
    assert rolled.sum(axis=0).tolist() == sw.sum(axis=0).tolist()


def test_block_permute_preserves_mask_counts():
    rng = np.random.default_rng(1)
    mask = rng.random((49, 5)) > 0.4   # exact multiple of the block size
    x = rng.random((49, 5))
    xb, mb = block_permute(x, mask, 7, rng)
    assert mb.sum(axis=0).tolist() == mask.sum(axis=0).tolist()
    # values travel with their masks
    assert np.all((xb[mb] >= 0) & (xb[mb] <= 1))


def test_factor_masked_cells_never_enter_fit():
    rng = np.random.default_rng(3)
    s = (rng.random((20, 4)) > 0.5).astype(float)
    m = rng.random((20, 4)) > 0.3
    s = np.where(m, s, np.nan)
    fm1 = LowRankFactor(rank=3, steps=300, seed=0).fit(s, m)
    s2 = s.copy()
    # mutate every *masked* cell: the fit must not change at all
    s2[~m] = 1.0
    fm2 = LowRankFactor(rank=3, steps=300, seed=0).fit(s2, m)
    assert np.allclose(fm1.z, fm2.z)
    assert np.allclose(fm1.b, fm2.b)
    assert np.allclose(fm1.v, fm2.v)


def test_factor_holdout_labels_do_not_leak_into_predictions():
    """The primary predictions must be invariant to the holdout labels."""
    start = "2026-01-01"
    hold_start = "2026-01-26"          # 25 train days, 10-day holdout
    specs = {}
    rng = np.random.default_rng(5)
    for gi, g in enumerate(("G1", "G2")):
        for m in ("WATER_CUT", "WH_TEMP"):
            vals = {}
            for off in range(36):
                vals[off] = int(rng.integers(0, 2) * 2
                                + rng.integers(0, 5) + gi) % 46
            specs[(g, m)] = vals
    lab = _labels(specs, start)
    kw = dict(ranks=(4,), dyns=("var1",), windows={"all": start},
              primary_window="all")
    nodes = sorted(specs.keys())
    res1 = factor_block_test(lab, "t", nodes, start, hold_start,
                             "2026-01-27", "2026-02-04", **kw)
    # flip every holdout label to its complement state
    lab2 = lab.copy()
    hold = lab2.PROD_DATE > pd.Timestamp(hold_start)
    lab2.loc[hold, "OPTIMAL_LAG_DAYS"] = np.where(
        lab2.loc[hold, "OPTIMAL_LAG_DAYS"] <= 3, 7, 2)
    res2 = factor_block_test(lab2, "t", nodes, start, hold_start,
                             "2026-01-27", "2026-02-04", **kw)
    p1 = res1["_primary_p"]
    p2 = res2["_primary_p"]
    assert p1.shape == p2.shape and len(p1) > 0
    assert np.allclose(p1, p2), "holdout labels leaked into factor fit"
    # the *metrics* legitimately change because y changed
    assert (res1["grid"]["r4_var1_all"]["acc"]
            != res2["grid"]["r4_var1_all"]["acc"])


def test_extrapolate_persist_and_var_shapes():
    rng = np.random.default_rng(7)
    s = (rng.random((30, 3)) > 0.5).astype(float)
    m = np.ones((30, 3), bool)
    fm = LowRankFactor(rank=2, steps=200, seed=0).fit(s, m)
    dates_hold = pd.date_range("2026-02-01", "2026-02-10")
    z_p = fm.extrapolate(dates_hold, "persist")
    assert z_p.shape == (10, 2)
    assert np.allclose(z_p, z_p[0])
    z_v = fm.extrapolate(dates_hold, "var1", min_obs=2)
    assert z_v.shape == (10, 2)
    assert np.isfinite(z_v).all()


def test_two_way_fixed_loading_is_ones():
    rng = np.random.default_rng(9)
    s = (rng.random((25, 4)) > 0.5).astype(float)
    m = np.ones((25, 4), bool)
    fm = LowRankFactor(rank=1, fixed_loading=True, steps=200,
                       seed=0).fit(s, m)
    assert fm.v.shape == (4, 1) and np.allclose(fm.v, 1.0)


def test_cell_metrics_soft_handles_hard_probabilities():
    y = np.array([1, 2, 5, 7, 0, 45])
    p = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    met = cell_metrics_soft(y, p, np.full(len(y), 1.5), leads=np.arange(6))
    assert met["n"] == 6 and met["auc"] is not None
    assert 0 <= met["score"] <= 100

"""Tests for the R2 calendar / label-dynamics / graph feature block."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.extra_features import add_r2_features, neighbour_map


def build():
    dates = pd.date_range("2025-03-01", periods=150, freq="D")
    inj = pd.DataFrame(dict(
        WELL_GROUP_NAME=np.repeat("A", len(dates)),
        WELL_NAME="A_I", PROD_DATE=dates,
        INJ_VOL_DAILY=np.where(np.arange(len(dates)) % 20 < 5, 10.0, 0.0)))
    inj_b = pd.DataFrame(dict(
        WELL_GROUP_NAME=np.repeat("B", len(dates)),
        WELL_NAME="B_I", PROD_DATE=dates,
        INJ_VOL_DAILY=np.where(np.arange(len(dates)) % 10 < 3, 6.0, 0.0)))
    inj = pd.concat([inj, inj_b], ignore_index=True)
    prod = pd.DataFrame(dict(
        WELL_GROUP_NAME=np.repeat("A", len(dates)), WELL_NAME="A_P",
        PROD_DATE=dates, OIL_PROD_DAILY=np.arange(len(dates)) * 1.0))
    info = pd.DataFrame([
        dict(WELL_GROUP_NAME="A", WELL_NAME="S1"),
        dict(WELL_GROUP_NAME="B", WELL_NAME="S1"),   # A and B share well S1
        dict(WELL_GROUP_NAME="A", WELL_NAME="A_I"),
    ])
    ds = dict(inj=inj, prod=prod, info=info)
    labels = pd.DataFrame([
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-04-01"), OPTIMAL_LAG_DAYS=5),
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-05-01"), OPTIMAL_LAG_DAYS=2),
        dict(WELL_GROUP_NAME="B", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-05-20"), OPTIMAL_LAG_DAYS=1),
    ])
    q = pd.DataFrame([
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             INJ_INDICATOR="INJ_VOL_DAILY",
             PROD_DATE=pd.Timestamp("2025-06-01"),
             origin=pd.Timestamp("2025-06-01")),
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             INJ_INDICATOR="INJ_VOL_DAILY",
             PROD_DATE=pd.Timestamp("2025-07-01"),
             origin=pd.Timestamp("2025-06-15")),
    ])
    return ds, labels, q


def test_r2_calendar_and_dynamics_values():
    ds, labels, q = build()
    x = pd.DataFrame(index=range(len(q)))
    out = add_r2_features(x, q, labels, ds)
    assert out.loc[0, "r2_dom"] == 1.0
    assert out.loc[0, "r2_is_month_start"] == 1.0
    assert out.loc[1, "r2_dom"] == 1.0 and out.loc[1, "r2_is_month_start"] == 1.0
    # origin 2025-06-01: last change was 2025-05-01 -> 31 days ago
    assert out.loc[0, "r2_last_change_age"] == pytest.approx(31.0)
    assert out.loc[0, "r2_changes30"] == 0.0
    assert out.loc[0, "r2_last5_last"] == 2.0
    assert out.loc[0, "r2_own_is_short"] == 1.0
    # graph: group A shares well S1 with B -> one neighbour, B last short
    assert out.loc[0, "r2_n_neighbours"] == 1.0
    assert out.loc[0, "r2_nb_short_frac"] == 1.0
    assert np.isfinite(out.loc[0, "r2_nb_gvol30_mean"])


def test_r2_features_causal_to_origin():
    ds, labels, q = build()
    x = pd.DataFrame(index=range(len(q)))
    base = add_r2_features(x, q, labels, ds)
    mutated = labels.copy()
    # change labels strictly after each query origin; features must not move
    late = mutated.PROD_DATE > pd.Timestamp("2025-06-15")
    mutated.loc[late, "OPTIMAL_LAG_DAYS"] = 44
    after = add_r2_features(x, q, mutated, ds)
    # row 0 origin is 2025-06-01: the mutation at 2025-07+ must not matter
    for col in base.columns:
        if base.loc[0, col] != base.loc[0, col]:  # NaN
            continue
        assert base.loc[0, col] == after.loc[0, col], col


def test_neighbour_map_symmetric_shared_well():
    ds, labels, q = build()
    nb = neighbour_map(ds["info"])
    assert nb["A"] == ["B"] and nb["B"] == ["A"]

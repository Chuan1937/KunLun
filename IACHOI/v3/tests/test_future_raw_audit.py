"""Unit tests for the R11 P0 future-raw audit (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.future_raw_audit import (_block_for_channel, build_block, evaluate,
                                 mask_regime)


def _series(n=120, seed=0, start="2025-10-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="D")
    s = pd.Series(rng.normal(size=n), index=idx)
    s.iloc[10:14] = np.nan
    return s


def test_future_features_match_manual_windows():
    s = _series()
    blk = _block_for_channel(s, "CH")
    t = s.index[80]
    manual_mean7 = np.nanmean(s.loc[t + pd.Timedelta(days=1):
                                    t + pd.Timedelta(days=7)])
    assert np.isclose(blk.loc[t, "CH_fut_mean_h7"], manual_mean7,
                      equal_nan=True)
    manual_past7 = np.nanmean(s.loc[t - pd.Timedelta(days=6):t])
    assert np.isclose(blk.loc[t, "CH_past_mean_h7"], manual_past7)
    avail = np.mean(~np.isnan(s.loc[t + pd.Timedelta(days=1):
                                    t + pd.Timedelta(days=7)]))
    assert np.isclose(blk.loc[t, "CH_fut_avail_h7"], avail)
    # windows running past the series end must be NaN
    assert np.isnan(blk.loc[s.index[-1], "CH_fut_mean_h7"])


def test_mask_regime_visibility():
    s = _series()
    blk = _block_for_channel(s, "CH").reset_index(drop=True)
    masked0 = mask_regime(blk, 0)
    assert masked0.filter(like="_fut_").isna().all().all()
    assert masked0.filter(like="_past_").notna().any().any()
    masked7 = mask_regime(blk, 7)
    for c in masked7.filter(like="_fut_").columns:
        h = int(c.rsplit("_h", 1)[1])
        if h <= 7:
            assert masked7[c].notna().any(), c
        else:
            assert masked7[c].isna().all(), c


def _chans():
    dates = pd.date_range("2025-10-01", periods=120, freq="D")
    rng = np.random.default_rng(3)
    chans = {}
    for tag in ("INJVOL", "PRES", "INJTEMP", "LIQ", "OIL", "WC", "PT", "MTP",
                "JOINT"):
        chans[tag] = pd.DataFrame(
            rng.normal(size=(120, 2)), index=dates, columns=["G1", "G2"])
    return chans


def _queries():
    return pd.DataFrame(dict(
        WELL_GROUP_NAME=["G1", "G1", "G2"],
        PROD_INDICATOR=["LIQ_PROD_DAILY", "WATER_CUT", "OIL_PROD_DAILY"],
        PROD_DATE=pd.to_datetime(["2025-12-01", "2025-12-05",
                                  "2025-12-03"])))


def test_build_block_own_channel_selection():
    chans = _chans()
    block, _ = build_block(chans, _queries(), "2025-11-15", "2026-01-28")
    assert len(block) == 3
    assert block["INJVOL_fut_mean_h7"].notna().all()
    # own channel populated exactly on the matching rows
    assert block.loc[0, "OWN_LIQ_fut_mean_h7"] == \
        _block_for_channel(chans["LIQ"]["G1"].sort_index(), "LIQ").loc[
            pd.Timestamp("2025-12-01"), "LIQ_fut_mean_h7"]
    assert np.isnan(block.loc[0, "OWN_OIL_fut_mean_h7"])
    assert block.loc[2, "OWN_OIL_fut_mean_h7"] == \
        _block_for_channel(chans["OIL"]["G2"].sort_index(), "OIL").loc[
            pd.Timestamp("2025-12-03"), "OIL_fut_mean_h7"]


def test_strict_origin_regime_has_no_post_origin_values():
    chans = _chans()
    q = _queries()
    origin = "2025-11-15"
    oq = q.copy()
    oq["PROD_DATE"] = pd.Timestamp(origin)
    origin_block, _ = build_block(chans, oq, origin, "2026-01-28")
    strict = mask_regime(origin_block, 0)
    assert strict.filter(like="_fut_").isna().all().all()
    assert strict.filter(like="_past_").notna().any().any()
    raw = _block_for_channel(chans["INJVOL"]["G1"].sort_index(), "INJVOL")
    assert np.isclose(strict.loc[0, "INJVOL_past_mean_h7"],
                      raw.loc[pd.Timestamp(origin), "INJVOL_past_mean_h7"])


def test_evaluate_runs_with_constant_inputs():
    y = np.array([0, 1, 5, 10, 44, 45])
    p = np.full(6, 0.6)
    s = np.full(6, 1.5)
    out = evaluate(y, p, s, pd.to_datetime(["2026-02-01"] * 6),
                   ["LIQ_PROD_DAILY"] * 6, "2026-01-13")
    assert out["rows"] == 6
    assert 0 <= out["score"] <= 100
    assert "15-46d" in out["per_lead_acc"]

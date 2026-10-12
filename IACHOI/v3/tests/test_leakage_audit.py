"""P0 leakage / masking / numerics audit tests (synthetic data only).

Covers the checklist of IACHOI/AGENT_EXECUTION_V3.md section 2:
- exact contest score formula edge cases (all 0 / all 3 / all 4 / all 45);
- missing vs true-zero semantics in group aggregation;
- flow log1p + scaling + channel concatenation numerics;
- normalizer invariance to post-cutoff raw;
- window invariance to observations after origin+H in both modes;
- labels after a scene origin never enter features or training scenes;
- lag_profile recovery of a known injection->production delay;
- decoder routing and posterior simplex;
- stable group hashing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.data import (Window, SignalStore, HistoricalLabels, lag_profile,
                     chronological_scenes, _aggregate_one)
from v3.decoder import decide, calibrate_short_logodds
from scoring import official_score


IND5 = ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
        "MAX_TUBING_PRES"]


def frames(days=170, start="2025-03-01"):
    dates = pd.date_range(start, periods=days, freq="D")
    rows = []
    for g, base in (("A", 1.0), ("B", 5.0)):
        for k, d in enumerate(dates):
            rows.append(dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}I",
                             PROD_DATE=d, INJ_VOL_DAILY=base + k % 7,
                             INJ_LIQ_DAILY=0.5, STEAM_INJ_PRES=3.0,
                             WH_TEMP=200.0))
    inj = pd.DataFrame(rows)
    rows = []
    for g, base in (("A", 10.0), ("B", 20.0)):
        for k, d in enumerate(dates):
            rows.append(dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}P",
                             PROD_DATE=d, LIQ_PROD_DAILY=base + k,
                             OIL_PROD_DAILY=base / 2 + k,
                             WATER_CUT=30.0, WH_TEMP=50.0,
                             MAX_TUBING_PRES=2.0))
    return {"inj": inj, "prod": pd.DataFrame(rows)}


def labels_frame():
    dates = pd.date_range("2025-03-01", periods=160, freq="D")
    rows = [dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
                 INJ_INDICATOR="INJ_VOL_DAILY", PROD_DATE=d,
                 OPTIMAL_LAG_DAYS=int(1 + (k % 5))) for k, d in enumerate(dates)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- scoring ---

def test_official_score_extreme_cases():
    assert official_score([0, 3, 4, 45], [0, 3, 4, 45])["score"] == 100.0
    r = official_score([0, 0], [3, 3])          # segment correct, MAE_short=3
    assert r["score"] == pytest.approx(60 + 0.3 * (100 - 90))
    r = official_score([3, 3], [0, 0])
    assert r["score"] == pytest.approx(60 + 0.3 * (100 - 90))
    r = official_score([4, 4], [4, 4])          # long only, perfect
    assert r["score"] == pytest.approx(60 + 10.0)
    r = official_score([45, 45], [4, 4])        # long MAE=41
    assert r["score"] == pytest.approx(60 + 0.1 * max(0, 100 - 82))
    r = official_score([0, 0], [4, 4])          # wrong segment, no long truth
    assert r["score"] == 0.0
    r = official_score([4, 45], [4, 4])
    assert r["score"] == pytest.approx(60 + 0.1 * max(0, 100 - 2 * 20.5))
    mixed = official_score([0, 1, 2, 3, 4, 45], [3, 3, 3, 3, 4, 4])
    assert mixed["segment_accuracy"] == 1.0
    assert mixed["short_mae"] == pytest.approx(1.5)
    assert mixed["long_mae"] == pytest.approx(20.5)
    assert mixed["score"] == pytest.approx(60 + 0.3 * 55 + 0.1 * 59)


def test_official_score_rejects_bad_predictions():
    for bad in ([0.5], [46], [-1], [np.nan]):
        with pytest.raises(ValueError):
            official_score([10], bad)
    with pytest.raises(ValueError):
        official_score([], [])


# ------------------------------------------------------ masking semantics ---

def test_missing_vs_true_zero_masks():
    ds = frames()
    inj = ds["inj"].copy()
    # Group A: observed true zero on 2025-03-02, missing 2025-03-03.
    inj.loc[(inj.WELL_GROUP_NAME == "A") &
            (inj.PROD_DATE == "2025-03-02"), "INJ_VOL_DAILY"] = 0.0
    inj.loc[(inj.WELL_GROUP_NAME == "A") &
            (inj.PROD_DATE == "2025-03-03"), "INJ_VOL_DAILY"] = np.nan
    ds["inj"] = inj
    store = SignalStore(ds)
    norm = store.normalizer("2025-06-01")
    snap = Window("2025-06-01", horizon_days=60)
    win = store.window("A", "2025-06-10", snap, norm)
    # window row 0 is target-95 = 2025-03-07; fetch absolute rows instead.
    x, m = store.groups["A"]
    days = list(store.dates)
    zero_i = days.index(pd.Timestamp("2025-03-02"))
    miss_i = days.index(pd.Timestamp("2025-03-03"))
    assert m[zero_i, 0] == 1.0 and x[zero_i, 0] == 0.0     # observed zero kept
    assert m[miss_i, 0] == 0.0 and x[miss_i, 0] == 0.0     # missing != zero (mask)
    # Mask channel concatenation: trailing channels are exactly the masks.
    assert win.shape == (128, 18)
    assert win[:, 9:].sum() > 0


def test_group_aggregation_missing_and_shared_days():
    dates = pd.date_range("2025-03-01", periods=3, freq="D")
    df = pd.DataFrame([
        dict(WELL_GROUP_NAME="G", PROD_DATE=dates[0], INJ_VOL_DAILY=5.0),
        dict(WELL_GROUP_NAME="G", PROD_DATE=dates[0], INJ_VOL_DAILY=np.nan),
        dict(WELL_GROUP_NAME="G", PROD_DATE=dates[1], INJ_VOL_DAILY=np.nan),
        dict(WELL_GROUP_NAME="G", PROD_DATE=dates[1], INJ_VOL_DAILY=np.nan),
        dict(WELL_GROUP_NAME="G", PROD_DATE=dates[2], INJ_VOL_DAILY=0.0),
    ])
    out = _aggregate_one(df, ("INJ_VOL_DAILY",), {"INJ_VOL_DAILY"}, {})
    assert out.loc[("G", dates[0]), "INJ_VOL_DAILY"] == 5.0   # NaN ignored
    assert np.isnan(out.loc[("G", dates[1]), "INJ_VOL_DAILY"])  # all missing
    assert out.loc[("G", dates[2]), "INJ_VOL_DAILY"] == 0.0   # true zero


# ----------------------------------------------------------- numerics -------

def test_flow_log1p_scaling_and_clip():
    ds = frames()
    store = SignalStore(ds)
    ident = (np.zeros(9, dtype=np.float32), np.ones(9, dtype=np.float32))
    snap = Window("2025-06-01", horizon_days=60)
    win = store.window("A", "2025-06-10", snap, ident)
    row = 95  # window row 95 is the target day
    raw = ds["inj"]
    v = raw[(raw.WELL_GROUP_NAME == "A") &
            (raw.PROD_DATE == "2025-06-10")].INJ_VOL_DAILY.iloc[0]
    assert win[row, 0] == pytest.approx(np.log1p(v), rel=1e-5)  # flow log1p
    assert win[row, 8] == pytest.approx(2.0)    # prod non-flow raw (no clip)
    assert win[row, 3] == pytest.approx(20.0)   # 200 clipped by the +-20 guard
    # clip at +-20
    big = ds["prod"].copy()
    big.loc[big.PROD_DATE == "2025-06-10", "WATER_CUT"] = 1e9
    win2 = SignalStore({"inj": ds["inj"], "prod": big}).window(
        "A", "2025-06-10", snap, ident)
    assert win2[row, 6] == 20.0
    # masked positions are exactly zero, not imputed values
    win3 = SignalStore({"inj": ds["inj"], "prod": big}).window(
        "A", "2025-06-10", Window("2025-06-01", horizon_days=60), ident)
    assert np.count_nonzero(win3[96:]) == 0


def test_normalizer_invariant_to_post_cutoff_observations():
    ds = frames()
    st1 = SignalStore(ds)
    n1 = st1.normalizer("2025-06-01")
    ds2 = {k: v.copy() for k, v in ds.items()}
    late = ds2["prod"].PROD_DATE > pd.Timestamp("2025-06-01")
    ds2["prod"].loc[late, "OIL_PROD_DAILY"] = 1e12
    n2 = SignalStore(ds2).normalizer("2025-06-01")
    np.testing.assert_allclose(n1[0], n2[0])
    np.testing.assert_allclose(n1[1], n2[1])


# ------------------------------------------------------- raw lookahead ------

def test_window_invariant_after_origin_plus_horizon():
    ds = frames()
    origin, horizon = "2025-06-01", 60
    perturbed = {k: v.copy() for k, v in ds.items()}
    late = perturbed["prod"].PROD_DATE > (
        pd.Timestamp(origin) + pd.Timedelta(days=horizon))
    perturbed["prod"].loc[late, "OIL_PROD_DAILY"] = -1e9
    a = SignalStore(ds)
    b = SignalStore(perturbed)
    norm = a.normalizer(origin)
    snap = Window(origin, horizon_days=horizon, allow_future_raw=True)
    win_a = a.window("A", "2025-07-01", snap, norm)
    win_b = b.window("A", "2025-07-01", snap, norm)
    np.testing.assert_array_equal(win_a, win_b)
    # causal mode is independent of everything after the target date
    causal = Window(origin, horizon_days=horizon, allow_future_raw=False)
    win_c = a.window("A", "2025-07-01", causal, norm)
    late_target = perturbed["prod"].PROD_DATE > pd.Timestamp("2025-07-01")
    perturbed["prod"].loc[late_target, "OIL_PROD_DAILY"] = -1e9
    win_d = SignalStore(perturbed).window("A", "2025-07-01", causal, norm)
    np.testing.assert_array_equal(win_c, win_d)
    # inside the allowed horizon the perturbation must be visible
    inside = perturbed["prod"].PROD_DATE == pd.Timestamp("2025-06-30")
    perturbed["prod"].loc[inside, "OIL_PROD_DAILY"] = -1e9
    win_e = SignalStore(perturbed).window("A", "2025-07-01", snap, norm)
    assert not np.array_equal(win_a, win_e)


# --------------------------------------------------- label boundaries -------

def test_labels_after_origin_never_enter_features():
    labels = pd.DataFrame([
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-04-01"), OPTIMAL_LAG_DAYS=1),
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-05-01"), OPTIMAL_LAG_DAYS=2),
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-05-21"), OPTIMAL_LAG_DAYS=44),
    ])
    origin, target = "2025-05-01", "2025-05-21"
    base = HistoricalLabels(labels).features("A", "OIL_PROD_DAILY",
                                             origin, target)
    assert base[0] == pytest.approx(2 / 45)  # last label <= origin only
    changed = labels.copy()
    changed.loc[changed.PROD_DATE > pd.Timestamp(origin), "OPTIMAL_LAG_DAYS"] = 0
    after = HistoricalLabels(changed).features("A", "OIL_PROD_DAILY",
                                               origin, target)
    np.testing.assert_array_equal(base, after)


def test_scenes_respect_origin_and_cutoff():
    labels = labels_frame()
    cutoff = pd.Timestamp("2025-07-01")
    scenes = chronological_scenes(labels, cutoff, horizon=92, stride=21,
                                  limit=100000)
    assert (scenes.PROD_DATE > scenes.origin).all()
    assert (scenes.PROD_DATE <=
            scenes.origin + pd.Timedelta(days=92)).all()
    assert scenes.PROD_DATE.max() <= cutoff
    changed = labels.copy()
    changed.loc[changed.PROD_DATE > cutoff, "OPTIMAL_LAG_DAYS"] = 0
    scenes2 = chronological_scenes(changed, cutoff, horizon=92, stride=21,
                                   limit=100000)
    # rows may be sampled, but every target value must be unchanged
    np.testing.assert_array_equal(
        scenes.sort_values(["origin", "PROD_DATE"]).OPTIMAL_LAG_DAYS.to_numpy(),
        scenes2.sort_values(["origin", "PROD_DATE"]).OPTIMAL_LAG_DAYS.to_numpy())


# ------------------------------------------------------------ lag profile ---

def test_lag_profile_recovers_known_delay():
    rng = np.random.default_rng(7)
    win = np.zeros((128, 18), dtype=np.float32)
    inj = rng.normal(size=128)
    win[:, 0] = inj
    true_lag = 12
    win[true_lag:, 4] = inj[:-true_lag] * 2.0     # production at t = inj t-12
    win[:, 9] = 1.0
    win[:, 13] = 1.0
    corr = lag_profile(win, 0)
    assert int(np.argmax(corr)) == true_lag
    assert corr.shape == (46,)
    assert np.isfinite(corr).all()
    # with no observed mask overlap the profile must be zero, not NaN
    win[:, 13] = 0.0
    zero = lag_profile(win, 0)
    assert (zero == 0).all()


def test_forward_lag_profile_uses_future_and_respects_masks():
    from v3.data import lag_profile_forward
    rng = np.random.default_rng(11)
    win = np.zeros((128, 18), dtype=np.float32)
    inj = rng.normal(size=128)
    true_lag = 20
    win[:, 0] = inj
    # future production rows 96..127 respond at delay 20
    win[true_lag:, 4] = inj[:-true_lag] * 2.0
    win[:, 9] = 1.0
    win[:, 13] = 1.0
    # causal boundary: future rows masked -> profile is empty
    win[96:, 13] = 0.0
    causal = lag_profile_forward(win, 0, forward=32)
    assert (causal == 0).all()
    # with future observations visible the delay is recovered
    win[96:, 13] = 1.0
    full = lag_profile_forward(win, 0, forward=32)
    assert int(np.argmax(full)) == true_lag
    assert np.isfinite(full).all()


def test_lagdataset_forward_profile_flag():
    from v3.data import LagDataset
    ds = frames()
    labels = labels_frame()
    query = pd.DataFrame([dict(WELL_GROUP_NAME="A",
        PROD_INDICATOR="OIL_PROD_DAILY", INJ_INDICATOR="INJ_VOL_DAILY",
        PROD_DATE=pd.Timestamp("2025-06-10"), origin=pd.Timestamp("2025-06-01"),
        OPTIMAL_LAG_DAYS=2)])
    store = SignalStore(ds)
    causal = LagDataset(store, labels, query, horizon=60,
                        allow_future_raw=False, norm_cutoff="2025-06-01",
                        with_forward_profile=True)
    item = causal[0]
    assert len(item) == 7
    assert (item[2] == 0).all()  # forward profile empty without future raw
    bi = LagDataset(SignalStore(ds), labels, query, horizon=60,
                    allow_future_raw=True, norm_cutoff="2025-06-01",
                    with_forward_profile=True)
    item_bi = bi[0]
    assert len(item_bi) == 7
    assert np.isfinite(item_bi[2]).all()


def test_sequence_cache_matches_dataset():
    from v3.data import LagDataset, SequenceCache
    ds = frames()
    labels = labels_frame()
    query = pd.DataFrame([
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             INJ_INDICATOR="INJ_VOL_DAILY",
             PROD_DATE=pd.Timestamp("2025-06-10"),
             origin=pd.Timestamp("2025-06-01"), OPTIMAL_LAG_DAYS=2),
        dict(WELL_GROUP_NAME="B", PROD_INDICATOR="WATER_CUT",
             INJ_INDICATOR="INJ_VOL_DAILY",
             PROD_DATE=pd.Timestamp("2025-06-12"),
             origin=pd.Timestamp("2025-06-01"), OPTIMAL_LAG_DAYS=7),
    ])
    data = LagDataset(SignalStore(ds), labels, query, horizon=60,
                      allow_future_raw=True, norm_cutoff="2025-06-01",
                      lookahead=45, compute_profiles=False)
    cache = SequenceCache(data)
    assert cache.seq.shape == (2, 141, 18)
    assert cache.history.shape == (2, 7)
    np.testing.assert_array_equal(cache.target, [2, 7])
    series, h, ind, group, target = data.sequence_only(0)
    np.testing.assert_array_equal(cache.seq[0], series)
    np.testing.assert_array_equal(cache.history[0], h)
    assert cache.ind[1] == 2 and target == 2


# --------------------------------------------------------------- decoder ----

def test_decoder_simplex_and_routing():
    p = np.full((4, 46), 1e-5)
    p[0, 0] = 1.0
    p[1, 12] = 1.0
    p[2, 45] = 1.0
    p[3, :4] = 1.0
    q = calibrate_short_logodds(p)
    np.testing.assert_allclose(q.sum(1), 1.0, atol=1e-6)
    d = decide(p, prior_short=0.48)
    assert d[0] <= 3 and d[1] >= 4 and d[2] >= 4
    with pytest.raises(ValueError):
        calibrate_short_logodds(np.full((2, 46), -1.0))


def test_decide_em_adapts_to_posterior_base_rate():
    from v3.decoder import decide_em
    # every row clearly short -> EM prior ~1.0 and all actions short
    p_short = np.full((50, 46), 1e-6)
    p_short[:, 1] = 1.0
    d, prior = decide_em(p_short, prior_short=0.48)
    assert prior > 0.9
    assert (d <= 3).all()
    # ambiguous posteriors: EM prior should equal the posterior short mass
    p_mix = np.full((10, 46), 1e-6)
    p_mix[:6, 2] = 1.0
    p_mix[6:, 20] = 1.0
    d2, prior2 = decide_em(p_mix, prior_short=0.2)
    assert prior2 == pytest.approx(0.6, abs=1e-3)
    assert (d2[:6] <= 3).all() and (d2[6:] >= 4).all()


def test_group_hash_stable_and_bounded():
    from v3.data import group_hash
    a = group_hash("G112")
    assert a == group_hash("G112")
    assert 1 <= a <= 2047
    assert isinstance(group_hash(42), int)

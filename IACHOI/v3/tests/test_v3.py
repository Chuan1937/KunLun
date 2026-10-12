"""Deterministic smoke tests: no private competition data needed."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.data import (Window, SignalStore, LagDataset, HistoricalLabels,
                     lag_profile, chronological_scenes)
from v3.decoder import decide, calibrate_short_logodds, select_bias
from v3.model import DualStreamLagTransformer, ordinal_loss
from scoring import official_score


def fixture():
    dates = pd.date_range("2025-03-01", periods=170, freq="D")
    inj = pd.DataFrame({
        "WELL_GROUP_NAME": "A", "WELL_NAME": "I", "PROD_DATE": dates,
        "INJ_VOL_DAILY": (np.arange(len(dates)) % 10).astype(float) + 1,
        "INJ_LIQ_DAILY": np.ones(len(dates)),
        "STEAM_INJ_PRES": np.ones(len(dates)) * 2,
        "WH_TEMP": np.ones(len(dates)) * 200
    })
    prod = pd.DataFrame({
        "WELL_GROUP_NAME": "A", "WELL_NAME": "P", "PROD_DATE": dates,
        "LIQ_PROD_DAILY": np.arange(len(dates)).astype(float) + 10,
        "OIL_PROD_DAILY": np.arange(len(dates)).astype(float) + 2,
        "WATER_CUT": np.ones(len(dates)) * 30,
        "WH_TEMP": np.ones(len(dates)) * 50,
        "MAX_TUBING_PRES": np.ones(len(dates)) * 2
    })
    labels = pd.DataFrame([
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-04-01"), OPTIMAL_LAG_DAYS=1),
        dict(WELL_GROUP_NAME="A", PROD_INDICATOR="OIL_PROD_DAILY",
             PROD_DATE=pd.Timestamp("2025-05-21"), OPTIMAL_LAG_DAYS=44),
    ])
    query = pd.DataFrame([dict(WELL_GROUP_NAME="A",
       PROD_INDICATOR="OIL_PROD_DAILY", INJ_INDICATOR="INJ_VOL_DAILY",
       PROD_DATE=pd.Timestamp("2025-05-21"), origin=pd.Timestamp("2025-05-01"),
       OPTIMAL_LAG_DAYS=44)])
    return {"inj": inj, "prod": prod}, labels, query


def test_window_cutoffs_and_future_raw():
    ds, labels, q = fixture()
    st = SignalStore(ds)
    norm = st.normalizer("2025-05-01")
    t = q.PROD_DATE.iloc[0]
    origin = "2025-05-01"
    a = st.window("A", t, Window(origin, horizon_days=40), norm)
    b = st.window("A", t,
                  Window(origin, horizon_days=40, allow_future_raw=True), norm)
    assert a.shape == b.shape == (128, 18)
    # Post-target raw is only visible in bidirectional mode up to origin+H.
    assert (a[96:, 9:] == 0).all()
    assert b[96:, 9:].sum() > 0
    # Horizon end = Jun10; observation after Jun10 is masked.
    assert (b[-11:, 9:] == 0).all()


def test_label_history_cannot_see_future_target():
    _, labels, q = fixture()
    hist = HistoricalLabels(labels)
    old = hist.features("A", "OIL_PROD_DAILY", "2025-05-01", "2025-05-21")
    assert old[0] == pytest.approx(1/45)
    modified = labels.copy()
    modified.loc[1, "OPTIMAL_LAG_DAYS"] = 3
    new = HistoricalLabels(modified).features("A", "OIL_PROD_DAILY",
                       "2025-05-01", "2025-05-21")
    np.testing.assert_array_equal(old, new)


def test_store_is_invariant_to_observations_after_horizon():
    ds, labels, q = fixture()
    store1 = SignalStore(ds)
    norm = store1.normalizer("2025-05-01")
    snap = Window("2025-05-01", horizon_days=40,
                  allow_future_raw=True)
    a = store1.window("A", "2025-05-21", snap, norm)
    ds2 = {k: df.copy() for k, df in ds.items()}
    late = ds2["prod"].PROD_DATE > pd.Timestamp("2025-06-10")
    ds2["prod"].loc[late, "OIL_PROD_DAILY"] = 999999
    b = SignalStore(ds2).window("A", "2025-05-21", snap, norm)
    np.testing.assert_array_equal(a, b)


def test_dataset_shapes_and_lag_profile():
    ds, labels, q = fixture()
    st = SignalStore(ds)
    dataset = LagDataset(st, labels, q, horizon=40,
                         allow_future_raw=True, norm_cutoff="2025-05-01")
    series, corr, h, ind, group, label = dataset[0]
    assert series.shape == (128, 18)
    assert corr.shape == (46,)
    assert h.shape == (7,)
    assert ind == 1
    assert group > 0
    assert label == 44
    assert np.isfinite(corr).all()


def test_model_posterior_and_gradient():
    model = DualStreamLagTransformer(dim=32, depth=1, heads=4, lookahead=32)
    x = torch.randn(3, 128, 18)
    correlation = torch.randn(3, 46)
    h = torch.randn(3, 7)
    idx = torch.tensor([0, 1, 4])
    grp = torch.tensor([1, 2, 3])
    output = model(x, correlation, h, idx, grp)
    assert output.shape == (3, 46)
    loss = ordinal_loss(output, torch.tensor([0, 6, 45]))
    loss.backward()
    assert torch.isfinite(loss)


def test_model_forward_profile_and_mask_padding():
    model = DualStreamLagTransformer(dim=32, depth=1, heads=4,
                                     forward_profile=True, lookahead=32)
    x = torch.randn(2, 128, 18)
    x[:, :, 9:] = 0.0          # everything unobserved: padding must not NaN
    x[0, :, 9] = 1.0
    fwd = torch.randn(2, 46)
    out = model(x, torch.randn(2, 46), torch.randn(2, 7),
                torch.tensor([0, 2]), torch.tensor([1, 2]), fwd)
    assert out.shape == (2, 46)
    assert torch.isfinite(out).all()
    pad = DualStreamLagTransformer._patch_padding(torch.zeros(1, 128, dtype=torch.bool))
    assert not pad.any()  # all-invalid days never mask every attention key


def test_model_profiles_in_model_match_numpy():
    from v3.data import lag_profile
    torch.manual_seed(3)
    seq = torch.randn(2, 141, 18)
    seq[:, :, 9:] = 1.0
    model = DualStreamLagTransformer(dim=32, depth=1, heads=4,
                                     profiles_in_model=True, lookahead=45)
    for ind in (0, 2, 4):
        got = model._torch_lag_profile(seq, torch.tensor([ind, ind]), 64, 95)
        want = np.stack([lag_profile(seq[i].numpy(), ind) for i in range(2)])
        np.testing.assert_allclose(got.numpy(), want, atol=1e-4)
    out = model(seq, None, torch.randn(2, 7), torch.tensor([0, 1]),
                torch.tensor([1, 2]), None)
    assert out.shape == (2, 46) and torch.isfinite(out).all()


def test_decoder_scores_and_probabilities():
    p = np.full((3,46), 1e-5)
    p[0, 0] = 1.
    p[1, 12] = 1.
    p[2, 45] = 1.
    post = calibrate_short_logodds(p)
    np.testing.assert_allclose(post.sum(1), np.ones(3))
    d = decide(p, prior_short=.48)
    assert d.shape == (3,)
    assert (d >= 0).all() and (d <= 45).all()
    assert d[0] <= 3
    assert d[1] >= 4
    chosen = select_bias(np.array([0, 12, 45]), p, .48, official_score)
    assert -1.0 <= chosen["bias"] <= 1.0


def test_target_guard():
    snap = Window("2025-05-01", horizon_days=40)
    with pytest.raises(ValueError):
        snap.assert_target("2025-04-30")
    with pytest.raises(ValueError):
        snap.assert_target("2025-06-20")



def test_lookahead_features_do_not_cross_horizon():
    from v3.lookahead import future_features, NAMES
    ds, labels, q = fixture()
    store = SignalStore(ds)
    norm = store.normalizer("2025-05-01")
    causal = future_features(q, store, norm, horizon=40,
                             allow_future_raw=False)
    full = future_features(q, store, norm, horizon=40,
                           allow_future_raw=True)
    assert causal.shape == full.shape == (1, len(NAMES))
    assert (causal.to_numpy() == 0).all()
    assert (full.to_numpy() != 0).any()
    ds2 = {k: frame.copy() for k, frame in ds.items()}
    future = ds2["prod"].PROD_DATE > pd.Timestamp("2025-06-10")
    ds2["prod"].loc[future, "OIL_PROD_DAILY"] = 999999
    changed = future_features(q, SignalStore(ds2), norm, horizon=40,
                              allow_future_raw=True)
    np.testing.assert_array_equal(full.to_numpy(), changed.to_numpy())


def test_foundation_probe_input_and_fake_timemoe():
    from v3.foundation_probe import visible_probe_inputs, normalize_context, timemoe_surprise
    seq = np.zeros((2,128,18), dtype=np.float32)
    seq[:, :9, :9] = 0.5
    seq[:, 9:] = 1.0
    past, pm, future, fm = visible_probe_inputs(seq, channel=0, horizon=7)
    assert past.shape == (2,96)
    assert future.shape == (2,7)
    norm, mu, scale = normalize_context(past, pm)
    assert norm.shape == (2,96)
    class MockTimeMoe:
        def generate(self, inputs, max_new_tokens):
            return torch.cat((inputs, torch.zeros((len(inputs), max_new_tokens))), dim=1)
    features = timemoe_surprise(MockTimeMoe(), seq, channel=0, horizon=7)
    assert features.shape == (2,2)
    assert np.isfinite(features).all()


def test_submission_archive_includes_all_runtime_requirements(tmp_path):
    import zipfile
    from argparse import Namespace
    from v3.train import package
    (tmp_path / "models").mkdir()
    (tmp_path / "submission").mkdir()
    (tmp_path / "models" / "v3.pt").write_bytes(b"temporary dummy for zip test")
    (tmp_path / "submission" / "test_optimal_lag_days.csv").write_text(
        "OPTIMAL_LAG_DAYS\\n1\\n", encoding="utf8")
    package(Namespace(work_dir=str(tmp_path)))
    with zipfile.ZipFile(tmp_path/"submission"/"submission_code.zip") as z:
        contents = set(z.namelist())
    assert {"predict.py", "requirements.txt", "requirements-v3.txt",
            "features.py", "scoring.py", "v3/data.py", "v3/model.py",
            "v3/decoder.py", "v3/train.py", "models/v3.pt"} <= contents

"""Lightweight tests for the small-DL probe helpers (no GPU, no raw data)."""
from __future__ import annotations
import numpy as np
import pytest

from scoring import official_score, threshold_decision
from v3 import dl_probe


def test_apply_decision_matches_threshold_decision():
    p = np.linspace(0.01, 0.99, 37)
    s = np.tile([0.2, 1.1, 2.4, 2.9], 10)[:37]
    long = np.full(37, 4.0)
    dec = dict(threshold=0.4, long_value=4, use_long_head=False)
    got = dl_probe.apply_decision(p, s, long, dec)
    expected = threshold_decision(p, s, 0.4, 4)
    np.testing.assert_array_equal(got, expected)
    assert official_score(np.zeros(37), got)["score"] >= 0


def test_apply_decision_supports_regressed_long_head():
    dec = dict(threshold=0.5, long_value=-1, use_long_head=True)
    p = np.array([0.1, 0.9])
    s = np.array([1.0, 2.0])
    long_pred = np.array([6.0, 30.0])
    got = dl_probe.apply_decision(p, s, long_pred, dec)
    np.testing.assert_array_equal(got, np.array([6, 2]))


def test_xgb_pred_reads_checkpoint_arrays(tmp_path):
    n = 5
    np.savez(tmp_path / "ckpt_F3.npz",
             **{"cfg|a0_r0|p": np.full(n, 0.3),
                "cfg|a0_r0|s": np.full(n, 1.5),
                "cfg|a0_r0|l": np.full(n, 9.0),
                "cfg|a0.3_r2_p0.4|p": np.full(n, 0.4),
                "cfg|a0.3_r2_p0.4|s": np.full(n, 1.0),
                "cfg|a0.3_r2_p0.4|l": np.full(n, 8.0)})
    out = dl_probe._xgb_pred(tmp_path, "a0_r0", "F3")
    assert set(out) == {"p", "s", "l"}
    np.testing.assert_allclose(out["p"], 0.3)
    out2 = dl_probe._xgb_pred(tmp_path, "a0.3_r2_p0.4", "F3")
    np.testing.assert_allclose(out2["l"], 8.0)


def test_xgb_pred_masks_missing_config_key(tmp_path):
    np.savez(tmp_path / "ckpt_F1.npz", **{"cfg|a0_r0|p": np.zeros(2)})
    with pytest.raises(KeyError):
        dl_probe._xgb_pred(tmp_path, "a0_r0", "F1")

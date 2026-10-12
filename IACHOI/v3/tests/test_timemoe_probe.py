"""Unit tests for the Time-MoE probe helpers (synthetic, no raw data)."""
from __future__ import annotations
import argparse
import json
import numpy as np
import pytest

from v3 import timemoe_probe


def _args(tmp_path, dl_dirs=""):
    return argparse.Namespace(xgb_dir=str(tmp_path / "xgb"),
                              work_dir=str(tmp_path / "tm"),
                              dl_dirs=dl_dirs)


def _write_fold(base, stem, y, p_scale=1.0):
    base.mkdir(parents=True, exist_ok=True)
    n = len(y)
    np.savez(base / stem, **{
        "y": y,
        "cfg|a0_r0|p": np.full(n, 0.4 * p_scale),
        "cfg|a0_r0|s": np.full(n, 1.0),
        "cfg|a0_r0|l": np.full(n, 8.0),
        "cfg|tm-xgb|p": np.full(n, 0.2 * p_scale),
        "cfg|tm-xgb|s": np.full(n, 2.0),
        "cfg|tm-xgb|l": np.full(n, 9.0),
    })


def test_load_candidates_and_fusion(tmp_path):
    y = np.array([0, 1, 2, 3, 4, 5] * 3)
    _write_fold(tmp_path / "xgb", "ckpt_F2.npz", y, p_scale=1.0)
    _write_fold(tmp_path / "tm", "timemoe_ckpt_F2.npz", y, p_scale=0.5)
    dl = tmp_path / "dl"
    dl.mkdir()
    n = len(y)
    np.savez(dl / "dl_F2.npz", p=np.full(n, 0.7), s=np.full(n, 0.5),
             l=np.full(n, 6.0), y=y)
    args = _args(tmp_path, dl_dirs=f"dualstream={dl}")
    cands = timemoe_probe.load_candidates("F2", args)
    for key in ("gbdt-a0_r0", "tm-xgb", "dualstream"):
        assert key in cands
    assert "gbdt-a0_r0+tm-xgb@0.25" in cands
    assert "gbdt-a0_r0+dualstream@0.5" in cands
    for c in cands.values():
        np.testing.assert_array_equal(c["y"], y)
    fused = cands["gbdt-a0_r0+tm-xgb@0.25"]["p"]
    # convex blend of 0.4 (gbdt) and 0.1 (tm): 0.75*0.4 + 0.25*0.1 = 0.325
    np.testing.assert_allclose(fused, 0.325, atol=1e-6)
    # s/l heads are taken from the GBDT base
    np.testing.assert_allclose(cands["gbdt-a0_r0+tm-xgb@0.25"]["s"], 1.0)


def test_load_candidates_rejects_row_mismatch(tmp_path):
    y = np.arange(6)
    _write_fold(tmp_path / "xgb", "ckpt_F2.npz", y)
    _write_fold(tmp_path / "tm", "timemoe_ckpt_F2.npz", y + 1)
    with pytest.raises(ValueError):
        timemoe_probe.load_candidates("F2", _args(tmp_path))


def test_read_npz_handles_object_columns(tmp_path):
    n = 4
    path = tmp_path / "timemoe_F1.npz"
    np.savez(path, yt=np.zeros(n),
             columns=np.array(["a", "b", "c"], dtype=object))
    data = timemoe_probe._read_npz(path)
    assert timemoe_probe._columns_of(data, path) == ["a", "b", "c"]


def test_columns_of_json_string(tmp_path):
    path = tmp_path / "x.npz"
    np.savez(path, columns=np.array(json.dumps(["f1", "f2"])))
    data = timemoe_probe._read_npz(path)
    assert timemoe_probe._columns_of(data) == ["f1", "f2"]


def test_fusion_weights_grid():
    assert timemoe_probe._fusion_weights("gbdt-a0.3_r2_p0.4", "tm-v2-xgb") == (
        0.1, 0.15, 0.25, 0.35, 0.5)
    assert timemoe_probe._fusion_weights("gbdt-a0.3_r2_p0.4", "tm-v2-st") == (
        0.1, 0.15, 0.25, 0.35, 0.5)
    assert timemoe_probe._fusion_weights("gbdt-a0_r0", "tm-xgb") == (0.25, 0.5)


def test_rank_blend_bounds_and_triple():
    a = np.array([0.1, 0.5, 0.9, 0.2])
    b = np.array([0.9, 0.1, 0.5, 0.2])
    p = timemoe_probe._rank_blend(a, b, 0.5)
    assert p.shape == a.shape and p.min() > 0 and p.max() <= 1
    t = timemoe_probe._rank_blend(a, b, 0.5, extra=(b, 0.25))
    assert t.shape == a.shape and np.isfinite(t).all()


def test_rank_blend_multi_weights():
    cands = {"a": {"p": np.array([0.9, 0.1, 0.5, 0.3])},
             "b": {"p": np.array([0.2, 0.8, 0.4, 0.6])},
             "c": {"p": np.array([0.5, 0.5, 0.5, 0.1])}}
    p = timemoe_probe._rank_blend_multi(cands, [("a", 0.5), ("b", 0.3),
                                                ("c", 0.2)])
    assert p.shape == (4,) and p.min() >= 0.001 and p.max() <= 0.999
    p2 = timemoe_probe._rank_blend_multi(cands, [("a", 1.0)])
    assert np.array_equal(np.argsort(p2), np.argsort(cands["a"]["p"]))


def test_select_decision_default_and_rank_order():
    dec = timemoe_probe._select_decision(np.array([]), np.array([]),
                                         np.array([]), np.array([]))
    assert dec["threshold"] == 0.40 and dec["long_value"] == 4
    assert (timemoe_probe._rank("gbdt-a0_r0")[0]
            < timemoe_probe._rank("tm-xgb")[0]
            < timemoe_probe._rank("gbdt-a0_r0+tm-xgb@0.25")[0])

"""Unit tests for projection row-key stamping/verification (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from v3.projection_audit import stamp_projection, verify_projection


def _q(n=5):
    return pd.DataFrame({
        "WELL_GROUP_NAME": [f"G{i % 2}" for i in range(n)],
        "PROD_INDICATOR": ["OIL_PROD_DAILY"] * n,
        "PROD_DATE": pd.date_range("2025-01-01", periods=n)})


def _data_dir(tmp_path):
    d = tmp_path / "data"
    (d / "train").mkdir(parents=True)
    (d / "test").mkdir()
    (d / "train" / "a.csv").write_text("x\n1\n", encoding="utf8")
    (d / "test" / "b.csv").write_text("y\n2\n", encoding="utf8")
    return d


def test_stamp_and_verify_roundtrip(tmp_path):
    d = _data_dir(tmp_path)
    q = _q()
    p = tmp_path / "proj.npz"
    np.savez_compressed(p, z=np.ones((5, 3), dtype=np.float16))
    stamp_projection(p, q, d)
    z = verify_projection(p, q, d)
    assert z.shape == (5, 3)
    assert z.dtype == np.float32


def test_verify_rejects_missing_keys(tmp_path):
    d = _data_dir(tmp_path)
    p = tmp_path / "proj.npz"
    np.savez_compressed(p, z=np.ones((5, 3), dtype=np.float16))
    with pytest.raises(ValueError, match="re-stamp"):
        verify_projection(p, _q(), d)


def test_verify_rejects_row_change(tmp_path):
    d = _data_dir(tmp_path)
    p = tmp_path / "proj.npz"
    np.savez_compressed(p, z=np.ones((5, 3), dtype=np.float16))
    q = _q()
    stamp_projection(p, q, d)
    q2 = q.copy()
    q2.loc[0, "WELL_GROUP_NAME"] = "GX"
    with pytest.raises(ValueError, match="row keys"):
        verify_projection(p, q2, d)


def test_verify_rejects_dataset_change(tmp_path):
    d = _data_dir(tmp_path)
    p = tmp_path / "proj.npz"
    np.savez_compressed(p, z=np.ones((5, 3), dtype=np.float16))
    q = _q()
    stamp_projection(p, q, d)
    (d / "train" / "a.csv").write_text("x\n9\n", encoding="utf8")
    with pytest.raises(ValueError, match="fingerprint"):
        verify_projection(p, q, d)


def test_stamp_rejects_wrong_row_count(tmp_path):
    d = _data_dir(tmp_path)
    p = tmp_path / "proj.npz"
    np.savez_compressed(p, z=np.ones((4, 3), dtype=np.float16))
    with pytest.raises(ValueError, match="misaligned"):
        stamp_projection(p, _q(), d)

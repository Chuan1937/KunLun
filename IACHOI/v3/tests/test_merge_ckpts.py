"""Unit tests for the prediction-checkpoint merge utility (synthetic)."""
from __future__ import annotations
import numpy as np

from v3 import merge_ckpts


def test_load_source_timemoe_and_dl_formats(tmp_path):
    tm = tmp_path / "timemoe"
    dl = tmp_path / "dl"
    tm.mkdir()
    dl.mkdir()
    n = 4
    np.savez(tm / "timemoe_ckpt_F2.npz",
             y=np.arange(n),
             meta_group=np.array(["G1"] * n),
             meta_indicator=np.array(["OIL_PROD_DAILY"] * n),
             meta_date=np.array(["2025-01-01"] * n),
             **{"cfg|tm-v2-st|p": np.full(n, 0.4),
                "cfg|tm-v2-st|s": np.full(n, 1.0),
                "cfg|tm-v2-st|l": np.full(n, 8.0)})
    np.savez(dl / "dl_F2.npz", p=np.full(n, 0.6), s=np.full(n, 2.0),
             l=np.full(n, 9.0), y=np.arange(n))
    part, y, meta = merge_ckpts.load_source(tm, "F2")
    assert set(part) == {"tm-v2-st"}
    np.testing.assert_array_equal(y, np.arange(n))
    assert "meta_group" in meta
    part2, y2, _ = merge_ckpts.load_source(dl, "F2")
    assert set(part2) == {"dualstream"}
    np.testing.assert_array_equal(y2, np.arange(n))


def test_merge_outputs_all_candidates(tmp_path):
    src_a = tmp_path / "a"
    src_b = tmp_path / "b"
    src_a.mkdir()
    src_b.mkdir()
    n = 3
    for src, name, val in ((src_a, "alpha", 0.1), (src_b, "beta", 0.9)):
        np.savez(src / "timemoe_ckpt_F1.npz", y=np.arange(n),
                 meta_group=np.array(["G"] * n),
                 meta_indicator=np.array(["OIL_PROD_DAILY"] * n),
                 meta_date=np.array(["2025-01-01"] * n),
                 **{f"cfg|{name}|p": np.full(n, val),
                    f"cfg|{name}|s": np.full(n, 1.0),
                    f"cfg|{name}|l": np.full(n, 8.0)})
    out = tmp_path / "out"
    import sys
    argv = sys.argv
    sys.argv = ["merge", "--out", str(out), "--sources", str(src_a),
                str(src_b)]
    try:
        merge_ckpts.main()
    finally:
        sys.argv = argv
    data = np.load(out / "timemoe_ckpt_F1.npz", allow_pickle=True)
    assert "cfg|alpha|p" in data.files and "cfg|beta|p" in data.files
    np.testing.assert_allclose(data["cfg|beta|p"], 0.9)


def _src(tmp_path, name, y, group=None, val=0.5):
    d = tmp_path / name
    d.mkdir()
    n = len(y)
    np.savez(d / "timemoe_ckpt_F2.npz", y=np.asarray(y),
             meta_group=np.array(group or [f"G{i}" for i in range(n)]),
             meta_indicator=np.array(["OIL_PROD_DAILY"] * n),
             meta_date=np.array(["2025-01-01"] * n),
             **{"cfg|m|p": np.full(n, val), "cfg|m|s": np.full(n, 1.0),
                "cfg|m|l": np.full(n, 8.0)})
    return d


def test_merge_fold_accepts_aligned_sources(tmp_path):
    a = _src(tmp_path, "a", [0, 1, 2])
    b = _src(tmp_path, "b", [0, 1, 2], val=0.9)
    merged, y, meta = merge_ckpts.merge_fold([a, b], "F2")
    np.testing.assert_array_equal(y, [0, 1, 2])
    assert "meta_group" in meta
    assert merged["m"]["p"].shape == (3,)


def test_merge_fold_rejects_misaligned_labels(tmp_path):
    a = _src(tmp_path, "a", [0, 1, 2])
    b = _src(tmp_path, "b", [2, 1, 0])
    import pytest
    with pytest.raises(ValueError, match="label rows differ"):
        merge_ckpts.merge_fold([a, b], "F2")


def test_merge_fold_rejects_misaligned_meta(tmp_path):
    a = _src(tmp_path, "a", [0, 1, 2])
    b = _src(tmp_path, "b", [0, 1, 2], group=["G1", "G0", "G2"])
    import pytest
    with pytest.raises(ValueError, match="meta_group rows differ"):
        merge_ckpts.merge_fold([a, b], "F2")


def test_merge_fold_rejects_cfg_length_mismatch(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    np.savez(d / "timemoe_ckpt_F2.npz", y=np.arange(3),
             meta_group=np.array(["G0", "G1", "G2"]),
             meta_indicator=np.array(["OIL_PROD_DAILY"] * 3),
             meta_date=np.array(["2025-01-01"] * 3),
             **{"cfg|m|p": np.full(2, 0.5), "cfg|m|s": np.full(2, 1.0),
                "cfg|m|l": np.full(2, 8.0)})
    import pytest
    with pytest.raises(ValueError, match="length"):
        merge_ckpts.merge_fold([d], "F2")

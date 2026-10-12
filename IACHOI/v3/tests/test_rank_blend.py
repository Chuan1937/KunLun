"""Tests for the rank-space blend helpers used by the TM package."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata

from v3.scan_final import _average_ranks, rank_blend, rank_blend_multi


def test_average_ranks_matches_scipy():
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 17, 100):
        a = rng.normal(size=n)
        if n > 3:  # include ties
            a[::3] = a[0]
        np.testing.assert_allclose(_average_ranks(a), rankdata(a),
                                   rtol=0, atol=1e-12)


def test_rank_blend_bounds_and_monotonicity():
    a = np.array([0.9, 0.1, 0.5, 0.3])
    b = np.array([0.2, 0.8, 0.4, 0.6])
    p = rank_blend(a, b, 0.5)
    assert p.shape == a.shape
    assert p.min() >= 0.001 and p.max() <= 0.999
    # weight 1 must be a monotone transform of b (order preserved)
    p1 = rank_blend(a, b, 1.0)
    assert np.array_equal(np.argsort(p1), np.argsort(b))
    # symmetric neutral blend
    np.testing.assert_allclose(rank_blend(a, b, 0.5),
                               rank_blend(b, a, 0.5), atol=1e-12)


def test_rank_blend_multi_normalizes_weights():
    a = np.array([0.9, 0.1, 0.5, 0.3])
    b = np.array([0.2, 0.8, 0.4, 0.6])
    c = np.array([0.5, 0.5, 0.5, 0.1])
    p = rank_blend_multi([a, b, c], [0.5, 0.25, 0.25])
    assert p.shape == a.shape and p.min() >= 0.001 and p.max() <= 0.999
    # unnormalized weights must give the same result
    np.testing.assert_allclose(p, rank_blend_multi([a, b, c], [2.0, 1.0, 1.0]),
                               atol=1e-12)
    # single-component with weight 1 is monotone in that component
    p1 = rank_blend_multi([b], [3.0])
    assert np.array_equal(np.argsort(p1), np.argsort(b))

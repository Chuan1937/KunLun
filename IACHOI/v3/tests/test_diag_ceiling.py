"""Unit tests for R7 diagnostic helpers (synthetic)."""
from __future__ import annotations

import numpy as np

from scoring import official_score, threshold_decision
from v3.diag_ceiling import ecdf_map, oracle_global, oracle_per_indicator


def test_ecdf_map_monotone_and_bounded():
    ref = np.linspace(0.0, 1.0, 100)
    values = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    q = ecdf_map(ref, values)
    assert np.all(np.diff(q) >= 0)
    assert q.min() > 0.0 and q.max() <= 1.0


def test_oracle_global_finds_separating_threshold():
    rng = np.random.default_rng(0)
    n = 2000
    y = np.where(rng.random(n) < 0.5, rng.integers(0, 4, n),
                 rng.integers(4, 46, n))
    p = np.where(y <= 3, rng.uniform(0.6, 1.0, n), rng.uniform(0.0, 0.4, n))
    s = np.clip(rng.normal(y, 0.5), 0, 3)
    best = oracle_global(y, p, s)
    default = official_score(y, threshold_decision(p, s, 0.40, 4))
    assert best["score"] > default["score"]
    assert 0.02 <= best["threshold"] <= 0.98


def test_oracle_per_indicator_structure():
    rng = np.random.default_rng(1)
    n = 1200
    y = np.where(rng.random(n) < 0.5, rng.integers(0, 4, n),
                 rng.integers(4, 46, n))
    p = np.where(y <= 3, rng.uniform(0.55, 1.0, n), rng.uniform(0.0, 0.45, n))
    s = np.clip(rng.normal(y, 0.5), 0, 3)
    ind = np.array(["A", "B", "C"] * (n // 3))
    out = oracle_per_indicator(y, p, s, ind)
    assert set(out["picks"]) == {"A", "B", "C"}
    assert 0.0 <= out["score"] <= 100.0
    assert 0.0 <= out["segment_accuracy"] <= 1.0

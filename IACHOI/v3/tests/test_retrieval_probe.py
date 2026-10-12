"""Unit tests for the R7-A retrieval probe (synthetic, CPU)."""
from __future__ import annotations

import numpy as np
import torch

from v3.retrieval_probe import (MetricNet, correction_stats, retrieve,
                                supcon_loss, train_metric)


class _Identity(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.normalize(x, dim=-1)


def test_supcon_loss_zero_without_negatives_and_finite_with():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(16, 8), dim=-1)
    loss = supcon_loss(z, torch.zeros(16, dtype=torch.long),
                       torch.zeros(16, dtype=torch.long))
    assert float(loss) == 0.0
    short = torch.tensor([0, 1] * 8)
    ind = torch.tensor([0] * 8 + [1] * 8)
    loss2 = supcon_loss(z, short, ind)
    assert np.isfinite(float(loss2))


def test_train_metric_returns_finite_losses():
    rng = np.random.default_rng(0)
    n, d = 256, 16
    z = rng.normal(size=(n, d)).astype(np.float32)
    y = np.where(rng.random(n) < 0.5, rng.integers(0, 4, n),
                 rng.integers(4, 46, n))
    ind = rng.integers(0, 3, n).astype(np.int64)
    net, losses = train_metric(z, y, ind, "cpu", lambda m: None, "test")
    assert isinstance(net, MetricNet)
    assert len(losses) > 0 and all(np.isfinite(v) for v in losses)


def test_retrieve_votes_track_nearest_memory_labels():
    rng = np.random.default_rng(0)
    d = 16
    n_mem = 400
    y_mem = np.where(rng.random(n_mem) < 0.5, rng.integers(0, 4, n_mem),
                     rng.integers(4, 46, n_mem))
    z_mem = rng.normal(size=(n_mem, d)).astype(np.float32)
    z_mem[y_mem <= 3] += 2.0
    z_q = z_mem[:60] + 0.01
    p, s, long_p = retrieve(_Identity(), z_mem, y_mem, z_q, "cpu", k=8,
                            temp=0.05)
    assert p.shape == (60,) and s.shape == (60,) and long_p.shape == (60,)
    assert ((p >= 0) & (p <= 1)).all()
    assert ((s >= 0) & (s <= 3)).all()
    assert ((long_p >= 4) & (long_p <= 45)).all()
    short_q = y_mem[:60] <= 3
    if short_q.any() and (~short_q).any():
        assert p[short_q].mean() > p[~short_q].mean()


def test_correction_stats_counts():
    y = np.array([1, 1, 10, 10])
    a = np.array([1, 10, 10, 1])
    b = np.array([1, 1, 1, 1])
    st = correction_stats(y, a, b)
    assert st["cand_only"] == 1
    assert st["ref_only"] == 1
    assert st["both"] == 1
    assert st["neither"] == 1

"""Unit tests for the R8 P1 HLF-Net label-trajectory probe (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from v3.hlf_probe import (HORIZON, HLFNet, build_samples, group_batches,
                          predict_probs, train_model)


def _labels():
    dates = pd.date_range("2025-12-01", "2026-02-28")
    rows = []
    for d in dates:
        for g, m, v in (("G1", "LIQ_PROD_DAILY", 1),
                        ("G1", "OIL_PROD_DAILY", 20),
                        ("G2", "LIQ_PROD_DAILY", 3)):
            rows.append(dict(WELL_GROUP_NAME=g, PROD_INDICATOR=m,
                             PROD_DATE=d, OPTIMAL_LAG_DAYS=v))
    return pd.DataFrame(rows)


def test_build_samples_respects_cutoff_and_masks():
    lab = _labels()
    samples = build_samples(lab, "2026-01-13", "2026-01-20",
                            groups=["G1", "G2"])
    assert len(samples) == 3
    for s in samples:
        assert s["x"].shape == (90, 4)
        assert s["ym"].shape == (HORIZON,)
        assert s["ym"][:7].sum() == 7        # Jan 14..20 within cutoff
        assert s["ym"][7:].sum() == 0        # beyond cutoff never targeted
        assert s["x"][-1, 1] == 1.0          # Jan 13 is a visible label


def test_group_batches_layout():
    lab = _labels()
    samples = build_samples(lab, "2026-01-13", "2026-01-20",
                            groups=["G1", "G2"])
    data = group_batches(samples)
    assert data["x"].shape == (2, 5, 90, 4)
    assert data["yv"].shape == (2, 5, HORIZON)
    assert data["ym"].shape == (2, 5, HORIZON)


def test_hlfnet_forward_shapes_and_training_smoke():
    lab = _labels()
    samples = build_samples(lab, "2026-01-13", "2026-01-20",
                            groups=["G1", "G2"])
    data = group_batches(samples)
    groups_index = {"G1": 0, "G2": 1}
    net = HLFNet(n_groups=2)
    x = torch.from_numpy(data["x"])
    gid = torch.tensor([groups_index[k[1]] for k in data["keys"]])
    last = torch.from_numpy(data["last"])
    out = net(x, gid, last)
    assert out.shape == (2, 5, HORIZON, 47)
    trained = train_model(data, groups_index, epochs=2, batch_groups=2,
                          device="cpu", log=None, seed=0)
    p, c = predict_probs(trained, data, groups_index, "cpu")
    assert p.shape == (2, 5, HORIZON)
    assert ((p >= 0) & (p <= 1)).all()
    assert c.shape == (2, 5, HORIZON, 46)
    assert np.allclose(c.sum(-1), 1.0, atol=1e-4)

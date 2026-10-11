"""CPU unit tests for the MMoE + graph-aggregation probe."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch

from v3.mmoe_probe import MMoEProbe, peer_aggregate
from v3.model import multitask_loss


def test_peer_aggregate_leave_one_out():
    meta = pd.DataFrame({
        "WELL_GROUP_NAME": ["G1", "G1", "G1", "G2"],
        "PROD_DATE": ["2025-01-01"] * 4,
    })
    z = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [9.0, 9.0]],
                 dtype=np.float32)
    peer, n_peer = peer_aggregate(meta, z)
    np.testing.assert_allclose(peer[0], [4.0, 0.0])   # mean of rows 1,2
    np.testing.assert_allclose(peer[1], [3.0, 0.0])
    np.testing.assert_allclose(peer[2], [2.0, 0.0])
    np.testing.assert_allclose(peer[3], [0.0, 0.0])   # no peer
    np.testing.assert_array_equal(n_peer, [2, 2, 2, 0])


def test_mmoe_forward_shapes_and_gather():
    net = MMoEProbe(d_in=16, n_experts=3, d_hidden=32, dropout=0.0, gated=True)
    x = torch.randn(10, 16)
    task = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    logits, short, long = net(x, task)
    assert logits.shape == (10, 46)
    assert short.shape == (10,) and long.shape == (10,)
    # selecting a task subset must equal the full-batch rows
    sub = net(x[:5], task[:5])
    torch.testing.assert_close(sub[0], logits[:5], atol=1e-5, rtol=0)


def test_mmoe_backward_shared_tower():
    net = MMoEProbe(d_in=16, n_experts=2, d_hidden=32, dropout=0.0,
                    gated=False)
    x = torch.randn(8, 16)
    task = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4])
    y = torch.tensor([0, 3, 2, 1, 4, 30, 20, 44])
    logits, short, long = net(x, task)
    loss = multitask_loss(logits, short, long, y)
    loss.backward()
    assert any(p.grad is not None for p in net.parameters()
               if p.requires_grad)

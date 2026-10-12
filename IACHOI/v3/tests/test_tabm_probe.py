"""CPU unit tests for the TabM + modulation probe (tiny shapes)."""
from __future__ import annotations
import pytest
import torch

pytest.importorskip("tabm")

from v3.model import multitask_loss
from v3.tabm_probe import TimeModulatedTabM


def _batch(b=6, d_in=12):
    torch.manual_seed(0)
    return torch.randn(b, d_in)


def test_forward_shapes_with_modulation():
    net = TimeModulatedTabM(d_in=12, ctx_idx=[0, 1, 2], d_ctx=3, k=4,
                            d_block=32, n_blocks=1, dropout=0.0)
    logits, short, long = net(_batch())
    assert logits.shape == (6, 4, 46)
    assert short.shape == (6, 4) and long.shape == (6, 4)
    assert torch.isfinite(logits).all()


def test_forward_without_modulation_and_backward():
    net = TimeModulatedTabM(d_in=12, ctx_idx=[0, 1, 2], d_ctx=3, k=4,
                            d_block=32, n_blocks=1, dropout=0.0,
                            modulation=False)
    x = _batch()
    logits, short, long = net(x)
    y = torch.tensor([0, 1, 2, 3, 4, 30])
    loss = multitask_loss(logits.reshape(-1, 46), short.reshape(-1),
                          long.reshape(-1), y.repeat_interleave(4))
    loss.backward()
    assert any(p.grad is not None for p in net.parameters()
               if p.requires_grad)

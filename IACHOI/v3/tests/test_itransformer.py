"""Unit tests for the compact iTransformer implementation (CPU, tiny)."""
from __future__ import annotations
import torch

from v3.itransformer import ITransformerLite
from v3.model import multitask_loss


def _batch(b=4, s=96, c=18):
    torch.manual_seed(0)
    return dict(sequence=torch.randn(b, s, c),
                history=torch.randn(b, 7),
                indicator=torch.randint(0, 5, (b,)),
                group=torch.randint(1, 2047, (b,)))


def test_forward_full_shapes():
    net = ITransformerLite(dim=16, depth=1, heads=4, dropout=0.0)
    out = _batch()
    logits, short, long = net.forward_full(
        out["sequence"], None, out["history"], out["indicator"],
        out["group"], None)
    assert logits.shape == (4, 46)
    assert short.shape == (4,) and long.shape == (4,)
    assert torch.isfinite(logits).all()


def test_forward_without_regression_heads():
    net = ITransformerLite(dim=16, depth=1, heads=4, dropout=0.0,
                           regression_heads=False)
    out = _batch()
    logits, short, long = net.forward_full(
        out["sequence"], None, out["history"], out["indicator"],
        out["group"], None)
    assert logits.shape == (4, 46)
    assert short is None and long is None


def test_loss_backward_and_wrong_channels_raises():
    net = ITransformerLite(dim=16, depth=1, heads=4, dropout=0.0)
    out = _batch()
    target = torch.tensor([1, 4, 30, 0])
    logits, short, long = net.forward_full(
        out["sequence"], None, out["history"], out["indicator"],
        out["group"], None)
    loss = multitask_loss(logits, short, long, target)
    loss.backward()
    grads = [p.grad is not None for p in net.parameters()
             if p.requires_grad]
    assert any(grads)
    try:
        net.forward_full(torch.randn(2, 96, 5), None, torch.randn(2, 7),
                         torch.zeros(2, dtype=torch.long),
                         torch.ones(2, dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for wrong channel count")


def test_requires_dim_divisible_by_heads():
    try:
        ITransformerLite(dim=10, depth=1, heads=4)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for dim % heads")

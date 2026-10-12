"""CPU unit tests for the lag-attention network (tiny shapes)."""
from __future__ import annotations
import torch

from v3.lagattn import LagAttentionNet
from v3.model import multitask_loss


def _batch(b=4):
    torch.manual_seed(0)
    return dict(sequence=torch.randn(b, 96, 18),
                history=torch.randn(b, 7),
                indicator=torch.randint(0, 5, (b,)),
                group=torch.randint(1, 2047, (b,)))


def test_forward_full_shapes_and_softmax():
    net = LagAttentionNet(dim=32, dropout=0.0)
    out = _batch()
    logits, short, long = net.forward_full(
        out["sequence"], None, out["history"], out["indicator"],
        out["group"], None)
    assert logits.shape == (4, 46)
    assert short.shape == (4,) and long.shape == (4,)
    prob = logits.softmax(-1)
    torch.testing.assert_close(prob.sum(-1), torch.ones(4), atol=1e-5, rtol=0)


def test_loss_backward():
    net = LagAttentionNet(dim=32, dropout=0.0)
    out = _batch()
    logits, short, long = net.forward_full(
        out["sequence"], None, out["history"], out["indicator"],
        out["group"], None)
    target = torch.tensor([0, 2, 3, 30])
    loss = multitask_loss(logits, short, long, target)
    loss.backward()
    assert any(p.grad is not None for p in net.parameters()
               if p.requires_grad)


def test_short_sequence_raises():
    net = LagAttentionNet(dim=32, dropout=0.0)
    try:
        net.forward_full(torch.randn(2, 40, 18), None, torch.randn(2, 7),
                         torch.zeros(2, dtype=torch.long),
                         torch.ones(2, dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for short sequences")

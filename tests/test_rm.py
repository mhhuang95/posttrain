import math

import torch

from posttrain.rm import bt_loss, pairwise_accuracy


def test_bt_loss_is_ln2_at_equal_rewards():
    r = torch.tensor([0.3, -1.2, 5.0])
    loss = bt_loss(r, r.clone())
    assert abs(loss.item() - math.log(2)) < 1e-6


def test_bt_loss_falls_as_margin_grows():
    zero = torch.zeros(1)
    l1 = bt_loss(torch.tensor([1.0]), zero)
    l2 = bt_loss(torch.tensor([2.0]), zero)
    assert l2.item() < l1.item() < math.log(2)
    # numerically stable at large margins (log(sigmoid(...)) would underflow)
    big = bt_loss(torch.tensor([100.0]), zero)
    assert 0.0 <= big.item() < 1e-6
    neg = bt_loss(zero, torch.tensor([100.0]))
    assert torch.isfinite(neg), "large negative margin must not produce inf/nan"


def test_bt_loss_is_batch_mean():
    chosen = torch.tensor([1.0, 3.0])
    rejected = torch.tensor([0.0, 3.0])
    expected = (-torch.log(torch.sigmoid(torch.tensor(1.0))) + math.log(2)) / 2
    assert abs(bt_loss(chosen, rejected).item() - expected.item()) < 1e-6


def test_pairwise_accuracy():
    chosen = torch.tensor([2.0, 1.0, 0.0])
    rejected = torch.tensor([1.0, 2.0, 0.0])
    acc = pairwise_accuracy(chosen, rejected)
    assert isinstance(acc, float)
    assert abs(acc - 1 / 3) < 1e-6, "ties are not wins"  # 1e-6: float32 mean

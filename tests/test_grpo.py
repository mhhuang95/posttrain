import torch

from posttrain.grpo import (extract_final_answer, group_advantages,
                            grpo_loss, verifiable_reward)


def test_group_advantages_normalizes_per_row():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0],
                            [1.0, 1.0, 1.0, 1.0]])
    adv = group_advantages(rewards)
    assert adv.shape == rewards.shape
    # row 0: mean 0.5, std 0.5 -> roughly +-1
    assert torch.allclose(adv[0], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-3)
    assert abs(adv[0].mean().item()) < 1e-5
    # row 1: no signal (all correct) -> zeros, never NaN
    assert torch.allclose(adv[1], torch.zeros(4))
    assert not torch.isnan(adv).any()


def test_grpo_loss_at_ratio_one():
    logps = torch.tensor([-5.0, -3.0, -4.0], requires_grad=True)
    old = logps.detach().clone()
    adv = torch.tensor([1.0, -1.0, 2.0])
    loss = grpo_loss(logps, old, adv, clip_eps=0.2)
    assert abs(loss.item() - (-adv.mean().item())) < 1e-6
    loss.backward()
    assert logps.grad is not None


def test_grpo_loss_clips_both_sides():
    # ratio = 2 (far above the 1.2 band)
    logp = torch.log(torch.tensor([2.0]))
    old = torch.zeros(1)
    # positive advantage: clipped term is the min -> -1.2
    up = grpo_loss(logp, old, torch.tensor([1.0]), clip_eps=0.2)
    assert abs(up.item() - (-1.2)) < 1e-4
    # negative advantage: unclipped term is the min -> +2.0
    down = grpo_loss(logp, old, torch.tensor([-1.0]), clip_eps=0.2)
    assert abs(down.item() - 2.0) < 1e-4


def test_extract_final_answer():
    assert extract_final_answer("steps...\n#### 42") == "42"
    assert extract_final_answer("#### 1,234.") == "1234"
    assert extract_final_answer("a #### 1 then b #### 2") == "2"
    assert extract_final_answer("no marker, the answer is 7") is None


def test_verifiable_reward():
    assert verifiable_reward("... #### 72", "72") == 1.0
    assert verifiable_reward("... #### 71", "72") == 0.0
    assert verifiable_reward("no marker at all", "72") == 0.0
    assert verifiable_reward("#### 1234", "1,234") == 1.0, \
        "gold gets the same normalization as the completion"

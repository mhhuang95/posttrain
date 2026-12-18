"""Reward model training objective. YOURS.

A reward model is the base model with a scalar head: r(x, y) = w . h_last,
trained on preference pairs by maximum likelihood under the Bradley-Terry
model: p(chosen > rejected) = sigmoid(r_c - r_r). This is the "RM" in
RLHF's SFT -> RM -> PPO, and the proxy that best_of_n.py overoptimizes
against (the mini reward-hacking experiment).

Contract (pinned by tests/test_rm.py — pure tensor math, no model):
- `bt_loss(chosen_rewards, rejected_rewards)`:
  - both (B,); returns the scalar mean of -log sigmoid(chosen - rejected);
  - equal rewards -> ln 2 exactly; loss falls monotonically as the margin
    grows; use F.logsigmoid, not log(sigmoid(...)) — the latter underflows
    for large negative margins.
- `pairwise_accuracy(chosen_rewards, rejected_rewards)`:
  - fraction of pairs with chosen strictly greater, as a plain float;
  - the standard RM eval number (RewardBench reports exactly this).

On the GPU box (scripts/run_rm.py): scalar head on the last hidden state of
the final non-padding token; LoRA on the backbone; the head itself is always
trainable.
"""

import torch
import torch.nn.functional as F


def bt_loss(chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor) -> torch.Tensor:
    return - F.logsigmoid(chosen_rewards - rejected_rewards).mean()


def pairwise_accuracy(chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor) -> float:
    return (chosen_rewards > rejected_rewards).float().mean().item()

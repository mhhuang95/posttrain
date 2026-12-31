"""GRPO + verifiable rewards, at toy scale. YOURS.

GRPO (DeepSeekMath, 2024) is PPO minus the learned critic: sample a GROUP of
G completions per prompt, score each with a reward, and use the reward's
position relative to the group as the advantage. With a verifiable reward
(the answer checks or it doesn't) there is no reward model to hack — this is
the RLVR recipe behind R1-style reasoning training, miniaturized here to a
GSM8K subset.

Contract (pinned by tests/test_grpo.py — pure tensor math + string parsing):
- `group_advantages(rewards)`:
  - rewards (B, G) — B prompts, G completions each;
  - returns (B, G): (r - group_mean) / (group_std + 1e-6), both computed
    PER ROW (unbiased=False std);
  - every row of the output has mean ~0; a row of identical rewards (all
    right or all wrong — no signal) returns zeros, not NaN.
- `grpo_loss(logps, old_logps, advantages, clip_eps)`:
  - all (N,) — one entry per completion, logps = sequence log-prob under the
    current policy, old_logps = under the policy that SAMPLED (detached);
  - ratio = exp(logps - old_logps); returns the scalar mean of
    -min(ratio * A, clamp(ratio, 1-eps, 1+eps) * A)   (PPO's clipped objective);
  - when logps == old_logps the ratio is 1 and the loss is exactly
    -mean(advantages); gradients flow through logps only.
- `extract_final_answer(text)`:
  - returns the content after the LAST "####" marker, stripped, with commas
    and a trailing period removed ("#### 1,234." -> "1234");
  - no "####" anywhere -> None (never a guess from prose).
- `verifiable_reward(completion, gold)`:
  - 1.0 when extract_final_answer(completion) == gold (string compare after
    the same normalization applied to gold), else 0.0 — including when the
    completion has no marker. Unhackable by construction: no partial credit.

The sampling loop (scripts/run_grpo.py, GPU box) wires these together:
G samples per prompt at temperature 1, rewards from the answer check,
advantages per group, one clipped-objective step on the LoRA params.
"""

import torch


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    return (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, keepdim=True, unbiased=False) + 1e-6) 


def grpo_loss(logps: torch.Tensor, old_logps: torch.Tensor,
              advantages: torch.Tensor, clip_eps: float = 0.2) -> torch.Tensor:
    ratio = torch.exp(logps - old_logps.detach())
    J = - torch.minimum(ratio * advantages.detach(), torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages.detach()).mean(dim = 0)
    return J

def extract_final_answer(text: str):
    _, marker, raw_answer = text.rpartition("####")
    if not marker:
        return None
    return raw_answer.strip().replace(",", "").removesuffix(".")


def verifiable_reward(completion: str, gold: str) -> float:
    extracted_answer = extract_final_answer(completion)
    return 1.0 if extracted_answer == gold.strip().replace(",", "").removesuffix(".") else 0.0

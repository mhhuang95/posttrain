"""DPO loss from scratch. YOURS — and do the derivation by hand once:
start from the RLHF objective (maximize reward with a KL leash to the
reference policy), substitute the closed-form optimal policy, and the reward
model drops out, leaving a loss over (chosen, rejected) pairs.

    L = -log sigmoid( beta * [ (log pi(yw|x) - log ref(yw|x))
                             - (log pi(yl|x) - log ref(yl|x)) ] )

Contract (pinned by tests/test_dpo.py — pure tensor math, no model):
- `sequence_logprob(logits, labels)`:
  - logits (B, T, V), labels (B, T) with -100 on ignored positions
    (prompt tokens and padding);
  - applies the causal SHIFT internally, HF-style: position t's logits
    predict labels[t+1] — so logits[:, :-1] scores labels[:, 1:];
  - returns (B,) — the SUM of log-probabilities of the non-ignored labels
    (sum, not mean: DPO's derivation is over sequence log-likelihoods).
- `dpo_loss(policy_chosen_logp, policy_rejected_logp,
            ref_chosen_logp, ref_rejected_logp, beta)`:
  - all four inputs (B,);
  - returns (loss, chosen_reward, rejected_reward): loss is the scalar mean
    over the batch; the rewards are beta * (policy - ref) per sequence,
    DETACHED — they're logging diagnostics, not part of the graph;
  - when policy == ref everywhere, loss == ln 2 exactly (sigmoid(0) = 1/2);
  - gradients flow through the policy logps only — the caller computes ref
    logps under torch.no_grad() (with LoRA, the reference model is free:
    disable the adapters and the base model IS the frozen reference).

The training step that uses this lives in scripts/run_dpo.py on the GPU box;
everything here must run on CPU.
"""

import torch
import torch.nn.functional as F


def sequence_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def dpo_loss(policy_chosen_logp, policy_rejected_logp,
             ref_chosen_logp, ref_rejected_logp, beta: float):
    raise NotImplementedError

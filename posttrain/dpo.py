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
    logits = logits[:, :-1, :]
    labels = labels[:, 1:]
    logprobs = F.log_softmax(logits, dim=-1)
    mask = labels != -100
    safe = labels.clamp(min=0)
    gathered = logprobs.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    result = (gathered * mask).sum(dim=-1)
    return result




def dpo_loss(policy_chosen_logp, policy_rejected_logp,
             ref_chosen_logp, ref_rejected_logp, beta: float):
    chosen_reward = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_reward = beta * (policy_rejected_logp - ref_rejected_logp)
    loss = - F.logsigmoid(chosen_reward - rejected_reward)
    return loss.mean(), chosen_reward.detach(), rejected_reward.detach()


# --- Variants, for the objective-design ablation (tests/test_dpo.py) ---
#
# Both reuse the margin h = (pi_logratio_chosen - pi_logratio_rejected) where
# pi_logratio_* = policy_logp - ref_logp (SimPO drops the ref entirely).


def ipo_loss(policy_chosen_logp, policy_rejected_logp,
             ref_chosen_logp, ref_rejected_logp, beta: float):
    """IPO (Azar et al., 2023): mean of (h - 1/(2*beta))**2.

    A squared target instead of -logsigmoid: DPO keeps pushing h to infinity
    on already-won pairs (overfitting the preference data); IPO pins the
    margin AT 1/(2*beta). Loss is exactly 0 when every pair's h equals it.
    Returns the scalar loss only.
    """
    h = (policy_chosen_logp - ref_chosen_logp) - (policy_rejected_logp - ref_rejected_logp)
    loss = (h - 1/(2*beta))**2
    return loss.mean()
    


def simpo_loss(policy_chosen_logp, policy_rejected_logp,
               chosen_len, rejected_len, beta: float, gamma: float):
    """SimPO (Meng et al., 2024): reference-free and length-normalized.

    -log sigmoid( beta * (chosen_logp/chosen_len - rejected_logp/rejected_len) - gamma )

    The division by length is the anti-verbosity device (a sum-logp margin
    conflates per-token quality with length); gamma is a required margin. No ref model: cheaper,
    but the KL leash is gone. Lengths are counts of SUPERVISED tokens (the
    non--100 labels), passed as tensors. ln 2 exactly when the normalized
    beta-margin equals gamma. Returns the scalar loss only.
    """
    h = policy_chosen_logp / chosen_len - policy_rejected_logp / rejected_len
    loss = - F.logsigmoid(beta * h - gamma)
    return loss.mean()
    

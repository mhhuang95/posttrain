"""LoRA from scratch. YOUR implementation (Session 1 of Phase 2).

Low-Rank Adaptation: freeze the base weights, learn a rank-r update
W + (alpha/r) * B @ A, where A is (r, in_features) and B is (out_features, r).

Contract (pinned by tests/test_lora.py):
- `LoRALinear(base: nn.Linear, r, alpha, dropout)` wraps a Linear:
  - the base weight/bias are FROZEN (requires_grad False);
  - A init: small random (kaiming or N(0, 1/r) both accepted); B init: ZEROS —
    so at init the wrapper's forward equals the base layer's exactly;
  - forward(x) = base(x) + (alpha/r) * dropout(x) @ A.T @ B.T.
- `inject_lora(model, cfg: LoraConfig) -> int` walks named modules and replaces
  every nn.Linear whose attribute name is in cfg.target_modules with a
  LoRALinear wrapping it; returns how many it replaced. Everything else is
  untouched (embeddings, lm_head, norms).
- `mark_only_lora_trainable(model)` sets requires_grad False on every param
  except LoRA A/B matrices.
- `merge_lora(model)` folds each adapter into its base weight in place
  (W += (alpha/r) * B @ A) and removes the wrappers, so the merged model's
  forward matches the wrapped model's (eval mode) and has zero extra params.

Keep dropout on the LoRA path only (never on the frozen path) — that's the
convention from the paper.
"""

import torch
import torch.nn as nn

from .config import LoraConfig


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float = 0.0):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


def inject_lora(model: nn.Module, cfg: LoraConfig) -> int:
    raise NotImplementedError


def mark_only_lora_trainable(model: nn.Module) -> None:
    raise NotImplementedError


def merge_lora(model: nn.Module) -> None:
    raise NotImplementedError

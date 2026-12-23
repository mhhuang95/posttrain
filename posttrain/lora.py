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

import math

import torch
import torch.nn as nn

from .config import LoraConfig


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        kwargs = {
            "device": base.weight.device,
            "dtype": base.weight.dtype,
        }
        self.a = nn.Linear(base.in_features, r, bias=False, **kwargs)
        self.b = nn.Linear(r, base.out_features, bias=False, **kwargs)
        self.alpha = alpha
        self.r = r
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        base_out = self.base(x)
        lora_out = self.b(self.a(self.dropout(x)))
        return base_out + (self.alpha / self.r) * lora_out


def inject_lora(model: nn.Module, cfg: LoraConfig) -> int:
    count = 0
    for name, module in model.named_modules():
        parent_path, separator, child = name.rpartition(".") 
        if child in cfg.target_modules and isinstance(module, nn.Linear):
            parent = model.get_submodule(parent_path)
            new_layer = LoRALinear(module, cfg.r, cfg.alpha, cfg.dropout)
            setattr(parent, child, new_layer)
            count += 1
    return count


def mark_only_lora_trainable(model: nn.Module) -> None:
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.a.requires_grad_(True)
            module.b.requires_grad_(True)


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    for name, module in model.named_modules():
        parent_path, separator, child = name.rpartition(".") 
        if isinstance(module, LoRALinear):
            parent = model.get_submodule(parent_path)
            module.base.weight.add_((module.alpha / module.r) * module.b.weight @ module.a.weight)
            setattr(parent, child, module.base)

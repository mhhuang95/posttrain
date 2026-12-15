import torch
import torch.nn as nn

from posttrain.config import LoraConfig
from posttrain.lora import LoRALinear, inject_lora, mark_only_lora_trainable, merge_lora

CFG = LoraConfig(r=4, alpha=8, dropout=0.0,
                 target_modules=("q_proj", "k_proj", "up_proj", "down_proj"))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16)
        self.k_proj = nn.Linear(16, 16)
        self.up_proj = nn.Linear(16, 32)
        self.down_proj = nn.Linear(32, 16)
        self.other = nn.Linear(16, 16)  # not a target: must stay plain

    def forward(self, x):
        h = self.q_proj(x) + self.k_proj(x) + self.other(x)
        return x + self.down_proj(torch.relu(self.up_proj(h)))


class Toy(nn.Module):
    """HF-ish naming so inject_lora's target matching is exercised."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 16)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.lm_head = nn.Linear(16, 10)  # not a target

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.lm_head(x)


def test_lora_linear_is_identity_at_init():
    torch.manual_seed(0)
    base = nn.Linear(16, 32)
    wrapped = LoRALinear(base, r=4, alpha=8, dropout=0.0)
    wrapped.eval()
    x = torch.randn(3, 16)
    assert torch.allclose(wrapped(x), base(x), atol=1e-6), \
        "B must be zero-initialized: the wrapper starts as the base layer"


def test_lora_linear_freezes_base():
    base = nn.Linear(16, 32)
    wrapped = LoRALinear(base, r=4, alpha=8)
    assert not base.weight.requires_grad
    assert base.bias is None or not base.bias.requires_grad
    # exactly two trainable tensors: A and B
    trainable = [p for p in wrapped.parameters() if p.requires_grad]
    assert len(trainable) == 2
    # gradients reach the adapters
    wrapped(torch.randn(2, 16)).sum().backward()
    assert all(p.grad is not None for p in trainable)


def test_inject_lora_replaces_targets_only():
    torch.manual_seed(0)
    model = Toy()
    n = inject_lora(model, CFG)
    assert n == 8, "4 target names x 2 blocks"
    for b in model.blocks:
        assert isinstance(b.q_proj, LoRALinear)
        assert isinstance(b.k_proj, LoRALinear)
        assert isinstance(b.up_proj, LoRALinear)
        assert isinstance(b.down_proj, LoRALinear)
        assert type(b.other) is nn.Linear
    assert type(model.lm_head) is nn.Linear


def test_mark_only_lora_trainable():
    torch.manual_seed(0)
    model = Toy()
    original = {id(p) for p in model.parameters()}
    inject_lora(model, CFG)
    mark_only_lora_trainable(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 16, "8 adapters x (A, B)"
    assert all(id(p) not in original for p in trainable), \
        "every original parameter must be frozen"


def test_merge_lora_matches_wrapped_forward():
    torch.manual_seed(0)
    model = Toy()
    inject_lora(model, CFG)
    # give the adapters real content, otherwise merge-of-zero proves nothing
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    model.eval()
    idx = torch.randint(0, 10, (2, 5))
    before = model(idx)

    n_params_wrapped = len(list(model.parameters()))
    merge_lora(model)
    after = model(idx)

    assert torch.allclose(before, after, atol=1e-5), \
        "merged weights must reproduce the wrapped forward"
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert len(list(model.parameters())) == n_params_wrapped - 16, \
        "merge removes the adapter tensors"

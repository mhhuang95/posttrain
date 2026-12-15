"""Model and training presets. Provided boilerplate — edit freely.

The local/dev split mirrors minilm: everything in tests/ runs on CPU with toy
modules and never downloads the base model; the real runs happen on a GPU box.
"""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-1.5B"
    dtype: str = "bfloat16"
    max_seq_len: int = 1024


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # Attention + MLP projections, the standard full-coverage choice.
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj")


@dataclass
class SFTConfig:
    dataset: str = "HuggingFaceH4/ultrachat_200k"
    num_examples: int = 20_000
    lr: float = 1e-4
    batch_size: int = 8
    grad_accum: int = 4
    max_steps: int = 1200
    warmup_steps: int = 50
    grad_clip: float = 1.0
    eval_every: int = 100
    seed: int = 0


@dataclass
class DPOConfig:
    dataset: str = "HuggingFaceH4/ultrafeedback_binarized"
    num_pairs: int = 10_000
    beta: float = 0.1
    lr: float = 5e-6
    batch_size: int = 4
    grad_accum: int = 8
    max_steps: int = 600
    warmup_steps: int = 30
    grad_clip: float = 1.0
    eval_every: int = 50
    seed: int = 0


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)

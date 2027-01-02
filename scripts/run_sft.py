"""LoRA SFT run. YOURS — the loop reuses the minilm patterns (warmup+cosine,
global-norm clip, one JSON object per eval to runs/<name>.jsonl + stdout).

GPU box only (downloads the base model). What the run must do:
1. Load Qwen/Qwen2.5-1.5B + tokenizer (trust the chat template; bf16 on cuda).
2. inject_lora + mark_only_lora_trainable; print the trainable-param count
   and percentage (classic LoRA sanity: well under 1%).
3. Stream cfg.sft.num_examples single-turn examples from cfg.sft.dataset,
   build (input_ids, labels) via chat.build_sft_example using the tokenizer's
   chat template for the prompt side, pad with chat.pad_batch.
4. AdamW on the LoRA params only; loss = F.cross_entropy over the shifted
   logits/labels (labels already carry -100 over prompt and padding).
5. Save the adapter state_dict (LoRA tensors only, a few MB) to
   checkpoints/<name>/ — never the full 1.5B model.

Usage:
  python scripts/run_sft.py --name sft-r16
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from posttrain.config import Config  # noqa: E402
from posttrain.lora import inject_lora, mark_only_lora_trainable
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def prepare_model_for_lora(model, cfg):
    count = inject_lora(model, cfg.lora)
    mark_only_lora_trainable(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_ratio = trainable_params / total_params
    print(f"trainable param count: {trainable_params}, trainable ratio: {trainable_ratio:.2%}.")
    return trainable_ratio

def load_model_and_tokenizer(cfg):
    model_name = cfg.model.name
    dtype = cfg.model.dtype
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to("cuda")
    return tokenizer, model


def main(cfg: Config, run_name: str) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="sft")
    args = parser.parse_args()
    os.makedirs("runs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    main(Config(), run_name=args.name)

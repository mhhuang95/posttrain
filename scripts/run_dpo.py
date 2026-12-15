"""DPO run on top of the SFT adapter. YOURS.

GPU box only. What the run must do:
1. Load the base model, inject LoRA, load the SFT adapter weights — that
   checkpoint is both the starting policy AND (with adapters disabled) the
   frozen reference. One model in memory, two behaviors:
     - policy logps: forward with adapters active, grads on;
     - ref logps: forward with adapters DISABLED (zero the LoRA path or flag
       it off), under torch.no_grad().
   Decide the disable mechanism in lora.py (e.g. an `enabled` flag on
   LoRALinear) — it must be exact, not approximate.
2. Stream cfg.dpo.num_pairs (prompt, chosen, rejected) from cfg.dpo.dataset;
   tokenize both completions against the same prompt; labels mask the prompt.
3. Per batch: sequence_logprob x4 (policy/ref x chosen/rejected),
   dpo.dpo_loss with cfg.dpo.beta; log loss, chosen/rejected rewards, and
   reward margin to runs/<name>.jsonl — the margin curve is the thing to
   watch (it should grow; the loss alone is hard to read).
4. Save the DPO adapter separately from the SFT adapter.

Usage:
  python scripts/run_dpo.py --name dpo-b0.1 --sft-checkpoint checkpoints/sft-r16
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from posttrain.config import Config  # noqa: E402


def main(cfg: Config, run_name: str, sft_checkpoint: str) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="dpo")
    parser.add_argument("--sft-checkpoint", required=True)
    args = parser.parse_args()
    os.makedirs("runs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    main(Config(), run_name=args.name, sft_checkpoint=args.sft_checkpoint)

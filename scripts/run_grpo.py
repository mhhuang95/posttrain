"""GRPO with verifiable rewards on a GSM8K subset. YOURS. GPU box only.

The toy-scale RLVR loop:
1. Start from the SFT adapter (it must at least produce the '#### <answer>'
   format sometimes, or every reward is 0 and there is no gradient signal —
   check the format rate FIRST; if it's ~0, SFT on a few hundred formatted
   GSM8K solutions before RL).
2. Per step: take B prompts, sample G completions each (temperature 1.0),
   score with grpo.verifiable_reward against the gold answers, compute
   grpo.group_advantages, one update via grpo.grpo_loss (old_logps = the
   sampling policy's, detached — recompute under no_grad if you take
   multiple updates per batch; with one update per batch, ratio starts at 1).
3. Log per step: mean reward (the accuracy proxy), fraction of groups with
   zero signal (all-same rewards), mean |advantage|, and completion length
   drift to runs/<name>.jsonl. Eval: exact-match accuracy on a held-out
   GSM8K slice every eval_every steps.
4. The writeup curve: held-out accuracy vs steps, SFT baseline as the
   horizontal line. At 1.5B expect modest but real movement; the length
   curve is the interesting secondary plot (does RL inflate reasoning
   length here too?).

Usage:
  python scripts/run_grpo.py --name grpo-g8 --sft-checkpoint checkpoints/sft-r16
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
    parser.add_argument("--name", default="grpo")
    parser.add_argument("--sft-checkpoint", required=True)
    args = parser.parse_args()
    os.makedirs("runs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    main(Config(), run_name=args.name, sft_checkpoint=args.sft_checkpoint)

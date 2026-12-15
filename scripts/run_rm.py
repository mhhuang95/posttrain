"""Train a reward model on preference pairs. YOURS. GPU box only.

What the run must do:
1. Base model + LoRA + a fresh scalar head (nn.Linear(hidden, 1), always
   trainable) reading the last hidden state at the final non-padding token.
2. Stream cfg.rm.num_pairs from cfg.rm.dataset; tokenize prompt+chosen and
   prompt+rejected; per batch, two forwards -> two reward vectors ->
   rm.bt_loss. Log loss + rm.pairwise_accuracy on a held-out slice to
   runs/<name>.jsonl.
3. Save head + adapter to checkpoints/<name>/. Report final held-out
   pairwise accuracy (sanity bar: comfortably above 0.5; UltraFeedback-style
   data usually lands 0.65-0.75 at this scale).

This RM is the proxy for scripts/best_of_n.py — the overoptimization
experiment needs it to be good-but-imperfect, which at 1.5B it will be.

Usage:
  python scripts/run_rm.py --name rm-r16
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from posttrain.config import Config  # noqa: E402


def main(cfg: Config, run_name: str) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="rm")
    args = parser.parse_args()
    os.makedirs("runs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    main(Config(), run_name=args.name)

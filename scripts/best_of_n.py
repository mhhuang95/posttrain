"""Best-of-n against the reward model: the reward-hacking experiment,
and the rejection-sampling data generator. YOURS. GPU box only.

The mini Gao-et-al. curve (Scaling Laws for Reward Model Overoptimization):
1. For each prompt in the fixed eval set, sample n completions from the SFT
   model (temperature ~0.9) for n in {1, 4, 16, 64}; keep the RM-best.
2. For each n, record: mean RM score of the kept completions (the PROXY,
   rises monotonically by construction) and the judged win-rate vs the n=1
   baseline plus the regression panel (the GOLD).
3. The writeup plot is proxy vs gold as n grows. If gold flattens or falls
   while proxy climbs, that's reward hacking made visible — inspect the
   n=64 winners by hand and quote the funniest one.

Same machinery, second use (Llama 2 §3.2): keep the RM-best completion per
TRAINING prompt and write them out as an SFT dataset -> one round of
rejection-sampling fine-tuning = the cheap on-policy method, closing the
online-vs-offline loop at this scale.

Usage:
  python scripts/best_of_n.py --sft-checkpoint checkpoints/sft-r16 \
      --rm-checkpoint checkpoints/rm-r16 --n 1 4 16 64
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from posttrain.config import Config  # noqa: E402


def main(cfg: Config, sft_checkpoint: str, rm_checkpoint: str, ns) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-checkpoint", required=True)
    parser.add_argument("--rm-checkpoint", required=True)
    parser.add_argument("--n", type=int, nargs="+", default=[1, 4, 16, 64])
    args = parser.parse_args()
    os.makedirs("runs", exist_ok=True)
    main(Config(), args.sft_checkpoint, args.rm_checkpoint, args.n)

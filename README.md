# posttrain

Post-training an open base model from scratch where it counts: hand-rolled
LoRA, DPO (+ IPO/SimPO), a Bradley–Terry reward model, best-of-n
overoptimization, and toy-scale GRPO with verifiable rewards, all on
**Qwen2.5-1.5B** — with a before/after eval that includes the regressions,
not just the wins.

## Result

> _Placeholder — headline table once the runs finish:_
> _win-rate vs base (LLM-as-judge, written rubric), SFT-only vs SFT+DPO at_
> _equal data budget, plus the regression panel (verbosity, refusals,_
> _capability probe)._

| model | win-rate vs base | avg response len | refusal rate (benign) |
| --- | --- | --- | --- |
| SFT | TBD | TBD | TBD |
| SFT + DPO | TBD | TBD | TBD |

## What's here

- `posttrain/lora.py` — LoRA from scratch: wrapper layer, injection, merge
- `posttrain/chat.py` — SFT example construction: prompt masking (-100), padding
- `posttrain/dpo.py` — sequence log-probs, the DPO loss from the derivation, plus IPO and SimPO for the objective ablation
- `posttrain/rm.py` — Bradley–Terry reward-model loss and pairwise accuracy
- `posttrain/grpo.py` — group-relative advantages, clipped objective, verifiable math reward
- `posttrain/evals.py` — judge harness (rubric, strict verdict parse, win-rate) + regression panel (refusal probe, length drift)
- `posttrain/config.py` — model / LoRA / SFT / DPO / RM / GRPO presets
- `scripts/` — the GPU-box runs: SFT, DPO, RM training, best-of-n, GRPO

Only `transformers` loads the base model; `peft`/`trl` are deliberately not
dependencies — LoRA, DPO, the RM objective, and GRPO are implemented here.

## Research-topic coverage

Each major post-training research topic has a concrete artifact in this repo:

| Topic | Where it lives |
| --- | --- |
| Preference optimization | `dpo.py` (DPO from the derivation), `scripts/run_dpo.py` |
| Objective design (DPO variants) | `ipo_loss`, `simpo_loss` + the ablation run |
| Reward modeling | `rm.py`, `scripts/run_rm.py` (held-out pairwise accuracy) |
| Reward hacking / overoptimization | `scripts/best_of_n.py`: RM score vs judged quality as n grows (mini Gao et al.) |
| Online vs offline | the same best-of-n output reused as rejection-sampling SFT data (Llama 2 §3.2) |
| Length / verbosity bias | `evals.length_report` + SimPO's length normalization |
| Alignment tax / regressions | `evals.is_refusal` (XSTest-style benign-prompt probe) + the regression panel |
| RLVR / reasoning RL | `grpo.py`, `scripts/run_grpo.py` on a GSM8K subset |
| LLM-as-judge evaluation | `evals.py`: rubric prompt, strict parsing, A/B randomization |

## Quickstart (any machine)

```bash
pip install -r requirements.txt
pytest tests/        # contract tests: pure CPU, no model download, ~seconds
```

The tests pin the contracts (LoRA identity-at-init and merge equivalence, SFT
label masking, DPO loss values against hand-computed cases, judge-harness
parsing). They fail on the stubs by design; implement the modules until green.

## Plan

Core pipeline:

1. **SFT**: LoRA (r=16, alpha=32, attention+MLP projections) on ~20k
   single-turn UltraChat examples; adapter-only checkpoints.
2. **DPO**: beta=0.1 on ~10k UltraFeedback pairs, starting from the SFT
   adapter; with LoRA, the frozen reference model is the same network with
   adapters disabled — one copy in memory.
3. **Eval**: fixed ~100-prompt set frozen before training; LLM-as-judge
   win-rate with a written rubric and randomized A/B order; regression panel
   (refusals on benign prompts, length drift, capability probe).
4. **Ablation**: SFT-only vs SFT+DPO at equal data budget.

Extensions (each one is a research topic made concrete):

5. **Reward model**: Bradley–Terry head on ~8k UltraFeedback pairs; report
   held-out pairwise accuracy.
6. **Overoptimization curve**: best-of-n against the RM for n in
   {1, 4, 16, 64} — plot proxy (RM score) vs gold (judged win-rate +
   regression panel) as n grows.
7. **Rejection-sampling round**: reuse the best-of-n winners as SFT data for
   one on-policy round; compare against offline DPO.
8. **Objective ablation**: DPO vs IPO vs SimPO on the same pairs, same
   budget; report win-rate and length drift per objective.
9. **Toy RLVR**: GRPO on a GSM8K subset from the SFT checkpoint; held-out
   exact-match accuracy vs steps, plus the length-drift curve.

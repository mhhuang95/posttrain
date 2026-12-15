# posttrain

Post-training an open base model from scratch where it counts: hand-rolled
LoRA and DPO on **Qwen2.5-1.5B**, with a before/after eval that includes the
regressions, not just the wins.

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
- `posttrain/dpo.py` — sequence log-probs and the DPO loss, from the derivation
- `posttrain/evals.py` — judge harness: rubric prompt, strict verdict parsing, win-rate
- `posttrain/config.py` — model / LoRA / SFT / DPO presets
- `scripts/run_sft.py`, `scripts/run_dpo.py` — the training runs (GPU box)

Only `transformers` loads the base model; `peft`/`trl` are deliberately not
dependencies — LoRA and DPO are implemented here.

## Quickstart (any machine)

```bash
pip install -r requirements.txt
pytest tests/        # contract tests: pure CPU, no model download, ~seconds
```

The tests pin the contracts (LoRA identity-at-init and merge equivalence, SFT
label masking, DPO loss values against hand-computed cases, judge-harness
parsing). They fail on the stubs by design; implement the modules until green.

## Plan

1. **SFT**: LoRA (r=16, alpha=32, attention+MLP projections) on ~20k
   single-turn UltraChat examples; adapter-only checkpoints.
2. **DPO**: beta=0.1 on ~10k UltraFeedback pairs, starting from the SFT
   adapter; with LoRA, the frozen reference model is the same network with
   adapters disabled — one copy in memory.
3. **Eval**: fixed ~100-prompt set frozen before training; LLM-as-judge
   win-rate with a written rubric and randomized A/B order; regression panel
   for what post-training made worse.
4. **Ablation**: SFT-only vs SFT+DPO at equal data budget.

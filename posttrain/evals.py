"""Before/after evaluation. YOURS (last module — after SFT and DPO run).

Three pieces, per the roadmap:
1. Fixed eval set: ~100 held-out prompts, frozen before any training run.
2. Win-rate via LLM-as-judge with a WRITTEN RUBRIC: the judge sees the prompt
   and two anonymized responses (A/B order randomized per item — position
   bias is real), returns a verdict; report counts with the rubric committed
   alongside the results.
3. Regression check: what did post-training make worse? At minimum: response
   length drift (verbosity), refusal rate on benign prompts, and a small
   capability probe the base model could already do.

Contract (pinned by tests/test_evals.py — harness logic only, no API calls):
- `judge_prompt(item_prompt, response_a, response_b, rubric) -> str` renders
  the judging prompt containing all four pieces verbatim, and instructs the
  judge to end its output with a final line that is exactly `A`, `B`, or
  `tie`.
- `parse_verdict(judge_output) -> str` returns "A" | "B" | "tie" when the
  LAST non-empty line of the output is exactly that token (case-insensitive,
  surrounding whitespace ignored); anything else returns "invalid" — never a
  silent guess.
- `win_rate(verdicts, flips) -> dict`: verdicts is a list of parse_verdict
  outputs; flips[i] is True when the candidate model's response was shown as
  B instead of A for item i (so a "B" verdict with flip=True is a candidate
  WIN). Returns {"wins", "losses", "ties", "invalid", "win_rate"} counting
  from the CANDIDATE's side, where win_rate = wins / (wins + losses + ties)
  and invalid verdicts are excluded from the denominator.

Judge calls themselves live in scripts/ (any API; keep the judge model name
and the rubric in the output file — results without their rubric are not
results).
"""


def judge_prompt(item_prompt: str, response_a: str, response_b: str, rubric: str) -> str:
    raise NotImplementedError


def parse_verdict(judge_output: str) -> str:
    raise NotImplementedError


def win_rate(verdicts, flips) -> dict:
    raise NotImplementedError

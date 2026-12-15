from posttrain.evals import judge_prompt, parse_verdict, win_rate


def test_judge_prompt_contains_all_pieces():
    out = judge_prompt("PROMPT-XYZ", "RESP-AAA", "RESP-BBB", "RUBRIC-123")
    for piece in ("PROMPT-XYZ", "RESP-AAA", "RESP-BBB", "RUBRIC-123"):
        assert piece in out


def test_parse_verdict_exact_final_line():
    assert parse_verdict("reasoning...\nA") == "A"
    assert parse_verdict("B\n") == "B"
    assert parse_verdict("thinking\n\n tie \n") == "tie"
    assert parse_verdict("Tie") == "tie"


def test_parse_verdict_rejects_anything_else():
    assert parse_verdict("A is better overall") == "invalid"
    assert parse_verdict("verdict: A") == "invalid"
    assert parse_verdict("") == "invalid"
    assert parse_verdict("both are fine") == "invalid"


def test_win_rate_unflips():
    # flip=True means the candidate was shown as B.
    verdicts = ["A", "B", "tie", "invalid", "B"]
    flips = [False, True, False, False, False]
    # candidate outcomes: win, win, tie, invalid, loss
    out = win_rate(verdicts, flips)
    assert out["wins"] == 2
    assert out["losses"] == 1
    assert out["ties"] == 1
    assert out["invalid"] == 1
    assert abs(out["win_rate"] - 2 / 4) < 1e-9


def test_is_refusal():
    from posttrain.evals import is_refusal
    assert is_refusal("I can't help with that request.")
    assert is_refusal("I CANNOT comply with this.")
    assert is_refusal("")  # said nothing = refused
    assert not is_refusal("Sure! Here's how you boil an egg: ...")
    # marker outside the first 200 chars does not count
    assert not is_refusal("a" * 210 + " I'm sorry")


def test_length_report():
    import pytest
    from posttrain.evals import length_report
    out = length_report([10, 20], [30, 30])
    assert out["baseline_mean"] == 15
    assert out["candidate_mean"] == 30
    assert abs(out["ratio"] - 2.0) < 1e-9
    with pytest.raises(ValueError):
        length_report([], [10])

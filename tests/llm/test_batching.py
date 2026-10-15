"""llm/batching.py: padding on either side, position ids from the mask, the assistant turn's index; the
speed test's checks of batched against one-at-a-time results with the tolerances of base.yaml batching (the
decided values as worked examples, NaN, no items, other tokens), the batch size it picks, the timed call
(an out-of-memory error is reported, not raised), and the checks passing on the tiny model's real paths."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.common.config import ConfigError, load_config  # noqa: E402
from elm.llm import batching  # noqa: E402
from elm.llm.batching import (  # noqa: E402
    ANSWERS, CANDIDATES, LETTERS, TURN_START_TOKEN, Check, assistant_starts, batching_checks, batching_tolerances,
    bench_batch_sizes, largest_passing, last_index, pad_rows, pad_token_id, position_ids_of, timed_call, token_ids,
)

ASSISTANT_TURN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
TOL = {"same_letter_min": 0.99, "letter_prob_max_diff": 0.01, "same_answer_min": 0.90, "logp_per_token_max_diff": 0.05}


def test_pad_rows_left_and_right():
    rows, pad = [[1, 2, 3], [4], []], 9
    ids, mask = pad_rows(rows, pad, "left")
    assert ids.tolist() == [[1, 2, 3], [9, 9, 4], [9, 9, 9]] and mask.tolist() == [[1, 1, 1], [0, 0, 1], [0, 0, 0]]
    ids, mask = pad_rows(rows, pad, "right")
    assert ids.tolist() == [[1, 2, 3], [4, 9, 9], [9, 9, 9]] and mask.tolist() == [[1, 1, 1], [1, 0, 0], [0, 0, 0]]
    assert ids.dtype == mask.dtype == torch.long
    with pytest.raises(ValueError):
        pad_rows(rows, pad, "middle")


def test_position_ids_count_real_tokens_only():
    left = torch.tensor([[1, 1, 1], [0, 0, 1]])
    assert position_ids_of(left).tolist() == [[0, 1, 2], [0, 0, 0]]        # pads: 0, like generate
    right = torch.tensor([[1, 1, 1], [1, 1, 0]])
    assert position_ids_of(right).tolist() == [[0, 1, 2], [0, 1, 0]]


def test_last_index():
    assert last_index([5, 7, 5, 8], 5) == 2 and last_index([5, 7], 9) == -1 and last_index([], 1) == -1


def test_pad_id_differs_from_the_end_of_turn_id(tokenizer):
    assert pad_token_id(tokenizer) == tokenizer.pad_token_id != tokenizer.eos_token_id


def test_assistant_turn_starts_at_its_im_start(tokenizer, prompt, prompts):
    rows = [token_ids(tokenizer, t) for t in (prompt, *prompts)]
    starts = assistant_starts(tokenizer, rows)
    tid = tokenizer.convert_tokens_to_ids(TURN_START_TOKEN)
    for row, s in zip(rows, starts):
        assert row[s] == tid and tid not in row[s + 1:]                  # the last turn of the prompt
        assert tokenizer.decode(row[s:]) == ASSISTANT_TURN and len(row) - s == 7
    assert assistant_starts(tokenizer, [token_ids(tokenizer, "short text")]) == [-1]


# ── batched = one at a time, within base.yaml batching ───────────────────────

def letter(chosen, **probs):
    return SimpleNamespace(chosen=chosen, probs={"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0, **probs})


def by_name(checks):
    return {c.name: c for c in checks}


def test_the_tolerances_are_the_decided_values_of_base_yaml(monkeypatch):
    assert batching_tolerances() == TOL == {k: float(v) for k, v in load_config()["batching"].items()}
    monkeypatch.setattr(batching, "load_config", lambda: {"batching": {**TOL, "same_leter_min": 0.99}})
    with pytest.raises(ConfigError, match="unknown keys"):            # a misspelt key is refused, never ignored
        batching_tolerances()
    monkeypatch.setattr(batching, "load_config", lambda: {"batching": {"same_letter_min": 0.99}})
    with pytest.raises(ConfigError, match="lacks"):                   # no tolerance in code to fall back on
        batching_tolerances()


def test_letters_the_same_letter_in_99_percent_and_probabilities_within_0_01():
    single = [letter("A", A=0.70, B=0.30) for _ in range(200)]
    near = [letter("A", A=0.704, B=0.296) for _ in range(199)] + [letter("B", A=0.49, B=0.51)]
    c = by_name(batching_checks(LETTERS, single, near, TOL))
    assert c["same_letter_min"].value == 0.995 and c["same_letter_min"].passed           # 199 of 200: passes 0.99
    assert not c["letter_prob_max_diff"].passed and c["letter_prob_max_diff"].value == pytest.approx(0.21)
    assert "1 of 200 orders" in c["letter_prob_max_diff"].detail
    three = [letter("A", A=0.705, B=0.295) for _ in range(197)] + [letter("B", A=0.4, B=0.6)] * 3
    c = by_name(batching_checks(LETTERS, single, three, TOL))
    assert c["same_letter_min"].value == 0.985 and not c["same_letter_min"].passed       # 197 of 200: fails
    close = [letter("A", A=0.709, B=0.291) for _ in range(200)]
    assert all(x.passed for x in batching_checks(LETTERS, single, close, TOL))            # 0.009 <= 0.01
    nan = [letter("A", A=math.nan, B=0.3)] + close[1:]
    c = by_name(batching_checks(LETTERS, single, nan, TOL))
    assert math.isnan(c["letter_prob_max_diff"].value) and not c["letter_prob_max_diff"].passed


def test_answers_90_percent_identical_word_for_word():
    single = [SimpleNamespace(text=f"A. Author{i}; B. Author") for i in range(50)]
    batched = [SimpleNamespace(text=g.text if i < 45 else g.text + " more") for i, g in enumerate(single)]
    (c,) = batching_checks(ANSWERS, single, batched, TOL)
    assert (c.name, c.value, c.passed) == ("same_answer_min", 0.9, True) and "45 of 50" in c.detail   # boundary passes
    batched[44] = SimpleNamespace(text="A. Author44 ; B. Author")                 # one space more is another answer
    (c,) = batching_checks(ANSWERS, single, batched, TOL)
    assert c.value == 0.88 and not c.passed
    assert c.line() == "same_answer_min 0.88 (min 0.9) FAIL: 44 of 50 answers identical word for word"


def test_candidates_log_p_per_token_within_0_05():
    def score(*logp, ids=None):
        return SimpleNamespace(token_logp=list(logp), token_ids=ids or list(range(len(logp))))
    single = [score(-1.0, -2.0, -0.5, -0.1, -0.4), score(-3.0)]
    batched = [score(-1.1, -2.0, -0.5, -0.1, -0.5), score(-3.0)]             # 5 tokens, log p differs by 0.2
    (c,) = batching_checks(CANDIDATES, single, batched, TOL)
    assert c.value == pytest.approx(0.04) and c.passed and "largest difference of a single token is 0.1" in c.detail
    batched[0] = score(-1.1, -2.1, -0.5, -0.1, -0.5)                          # 0.3 over 5 tokens: 0.06 fails
    assert not batching_checks(CANDIDATES, single, batched, TOL)[0].passed
    other_tokens = [score(-1.0, -2.0, -0.5, -0.1, -0.4, ids=[9, 9, 9, 9, 9]), score(-3.0)]
    assert batching_checks(CANDIDATES, single, other_tokens, TOL)[0].value == math.inf   # tokenised differently
    with_nan = [score(-1.0, math.nan, -0.5, -0.1, -0.4), score(-3.0)]
    assert not batching_checks(CANDIDATES, single, with_nan, TOL)[0].passed
    assert batching_checks(CANDIDATES, [score()], [score()], TOL)[0].passed          # an empty candidate: nothing differs


def test_no_items_fail_and_lists_of_other_lengths_are_refused():
    assert [(c.name, c.passed) for c in batching_checks(LETTERS, [], [], TOL)] == [
        ("same_letter_min", False), ("letter_prob_max_diff", False)]
    with pytest.raises(ValueError, match="2 one-at-a-time results against 1"):
        batching_checks(ANSWERS, [SimpleNamespace(text="a")] * 2, [SimpleNamespace(text="a")], TOL)
    with pytest.raises(ValueError, match="path must be one of"):
        batching_checks("logits", [], [], TOL)


def test_the_batch_size_is_the_largest_that_fitted_and_passed():
    ok, bad = Check("same_answer_min", 1.0, 0.9, True, ""), Check("same_answer_min", 0.5, 0.9, False, "")
    assert largest_passing({1: [], 8: [ok], 32: [bad]}) == 8
    assert largest_passing({1: [], 8: [ok], 32: None}) == 8             # 32 ran out of GPU memory
    assert largest_passing({1: [], 8: [bad], 32: [bad]}) == 1           # only one at a time: batched runs wait for a fix
    assert largest_passing({1: None}) is None


def test_timed_call_reports_an_out_of_memory_error_instead_of_raising():
    t = timed_call(lambda: 41 + 1)
    assert (t.out, t.fits) == (42, True) and t.seconds >= 0
    assert t.peak_bytes is None or t.peak_bytes > 0                     # None on a machine without a GPU

    def too_big():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    t = timed_call(too_big)
    assert (t.out, t.fits) == (None, False)
    with pytest.raises(ZeroDivisionError):                              # any other error still ends the call
        timed_call(lambda: 1 / 0)


def test_each_batch_size_is_timed_checked_against_the_reference_and_reported():
    def answers(b):                       # batch 8 changes 10 of 50 answers; batch 32 runs out of GPU memory
        if b == 32:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return [SimpleNamespace(text=f"answer {i}" + (" changed" if b == 8 and i < 10 else "")) for i in range(50)]
    seen = []
    bench = bench_batch_sizes(ANSWERS, answers, [32, 8, 2], tolerances=TOL,
                              report=lambda label, t, checks: seen.append((label, t.fits, checks and checks[0].passed)))
    assert sorted(bench.timed) == [1, 2, 8, 32] and bench.reference is bench.timed[1]      # batch 1 added, run first
    assert seen == [(1, True, []), (2, True, True), (8, True, False), (32, False, None)]
    assert bench.checks[8][0].value == 0.8 and bench.checks[32] is None and bench.batch_size == 2
    assert set(bench.per_item(50)) == {1, 2, 8}                     # seconds per answer of the runs that fitted

    seen.clear()                          # a given reference (the uncached candidates) also checks batch 1
    score = SimpleNamespace(token_ids=[1, 2], token_logp=[-1.0, -2.0])
    bench = bench_batch_sizes(CANDIDATES, lambda b: [score], [4], reference=lambda: [score], tolerances=TOL,
                              report=lambda label, t, checks: seen.append(label))
    assert seen == ["reference", 1, 4] and all(c.passed for b in (1, 4) for c in bench.checks[b])
    assert bench_batch_sizes(ANSWERS, lambda b: [], [2], reference=lambda: [],
                             tolerances=TOL).batch_size is None    # no items compared: nothing passes


def test_the_tiny_models_batched_paths_pass_every_check(tiny_model, tokenizer, prompt, prompts):
    """The three real paths at batch 3 (letters, answers) or 2 (candidates, cached) against one at a time
    (candidates: uncached), as the speed test runs them."""
    from elm.authorship.questions.mc4 import LETTERS4
    from elm.llm.generation import generate_batch
    from elm.llm.scoring import candidate_logprobs, letter_readout_batch
    texts = [prompt, *prompts]
    checks = batching_checks(LETTERS, letter_readout_batch(tiny_model, tokenizer, texts, LETTERS4, batch_size=1),
                             letter_readout_batch(tiny_model, tokenizer, texts, LETTERS4, batch_size=3))
    checks += batching_checks(ANSWERS, generate_batch(tiny_model, tokenizer, texts, 6, batch_size=1),
                              generate_batch(tiny_model, tokenizer, texts, 6, batch_size=3))
    candidates = ["S. Wu; J. Park", "A. One", "B. Two; C. Three; D. Four"]
    checks += batching_checks(CANDIDATES,
                              candidate_logprobs(tiny_model, tokenizer, prompts[2], candidates, batch_size=1, cache_prompt=False),
                              candidate_logprobs(tiny_model, tokenizer, prompts[2], candidates, batch_size=2))
    assert [c.name for c in checks] == ["same_letter_min", "letter_prob_max_diff", "same_answer_min", "logp_per_token_max_diff"]
    assert all(c.passed for c in checks), [c.line() for c in checks]

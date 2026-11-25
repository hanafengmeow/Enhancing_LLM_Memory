"""The step's model calls on the tiny random model: greedy continuations equal the core's greedy decoding, the answer
starts are the most likely distinct first tokens, and a continuation's log probabilities are the model's."""

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.batching import token_ids                          # noqa: E402
from shared_core.llm.generation import generate_batch, stop_token_ids   # noqa: E402
from shared_core.prompt import open_prompt                              # noqa: E402

from starts_choice.answer.generate import answer_starts, continue_rows, score_spans   # noqa: E402

TITLES = [("Student Team Learning", 1984), ("Attention Is All You Need", 2017), ("One-Dimensional Simulation of Clay Drying", 2000)]


@pytest.fixture
def prompts(tokenizer):
    return [open_prompt(tokenizer, t, y) for t, y in TITLES]


def test_continue_rows_is_the_core_s_greedy_decoding(tokenizer, tiny_model, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]
    ours = continue_rows(tiny_model, tokenizer, rows, 6, batch_size=2)
    core = generate_batch(tiny_model, tokenizer, prompts, max_new_tokens=6, batch_size=2)
    assert [(g.text, g.token_ids, g.finish_reason) for g in ours] == [(g.text, g.token_ids, g.finish_reason) for g in core]
    assert all(g.n_tokens <= 6 for g in ours)


def test_answer_starts_are_the_most_likely_distinct_first_tokens(tokenizer, tiny_model, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]
    starts = answer_starts(tiny_model, tokenizer, rows, 5, batch_size=2)
    stops = stop_token_ids(tiny_model, tokenizer)
    assert [len(s) for s in starts] == [5, 5, 5]
    for row, chosen in zip(rows, starts):
        with torch.no_grad():
            logps = tiny_model(input_ids=torch.tensor([row])).logits[0, -1].float().log_softmax(-1)  # the row alone, no padding
        assert [s["logp"] for s in chosen] == sorted((s["logp"] for s in chosen), reverse=True)
        assert [s["rank"] for s in chosen] == sorted(s["rank"] for s in chosen) and chosen[0]["rank"] >= 1
        keys = [s["text"].strip().lower() for s in chosen]
        assert all(keys) and len(set(keys)) == 5 and not {s["token_id"] for s in chosen} & stops
        for s in chosen:
            assert s["text"] == tokenizer.decode([s["token_id"]]) and abs(s["logp"] - float(logps[s["token_id"]])) < 1e-4
        better = [t for t in torch.argsort(logps, descending=True).tolist()[:chosen[-1]["rank"]]]
        skipped = [t for t in better if t not in {s["token_id"] for s in chosen}]
        assert all(t in stops or not tokenizer.decode([t]).strip() or tokenizer.decode([t]).strip().lower() in keys for t in skipped)


def test_score_spans_reads_the_log_probability_of_every_target_token(tokenizer, tiny_model, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]
    targets = [token_ids(tokenizer, t) for t in ("Ann Lee; Bo Park", "Eve Stone", "R. Slavin; N. Madden; R. Stevens")]
    spans = [(f"s{i}", r, t) for i, (r, t) in enumerate(zip(rows, targets))]
    got = score_spans(tiny_model, tokenizer, spans, batch_size=2)
    assert [len(g) for g in got] == [len(t) for t in targets]
    for (_, prefix, target), logps in zip(spans, got):
        with torch.no_grad():
            alone = tiny_model(input_ids=torch.tensor([prefix + target])).logits[0].float().log_softmax(-1)
        want = [float(alone[len(prefix) - 1 + j, t]) for j, t in enumerate(target)]
        assert max(abs(a - b) for a, b in zip(logps, want)) < 1e-4
    one_batch = score_spans(tiny_model, tokenizer, spans, batch_size=3)             # another batching: the same scores
    assert [x for g in one_batch for x in g] == pytest.approx([x for g in got for x in g], abs=1e-4)


def test_score_spans_refuses_an_empty_side_and_a_model_in_training(tokenizer, tiny_model, prompts):
    row = token_ids(tokenizer, prompts[0])
    with pytest.raises(ValueError, match="at least one token"):
        score_spans(tiny_model, tokenizer, [("s", row, [])], batch_size=2)
    with pytest.raises(ValueError, match="at least one token"):
        score_spans(tiny_model, tokenizer, [("s", [], row)], batch_size=2)
    with pytest.raises(ValueError, match="exceed context limit"):
        score_spans(tiny_model, tokenizer, [("s", row, row * 40)], batch_size=2)
    tiny_model.train()
    try:
        with pytest.raises(ValueError, match="model.eval"):
            score_spans(tiny_model, tokenizer, [("s", row, row)], batch_size=2)
    finally:
        tiny_model.eval()

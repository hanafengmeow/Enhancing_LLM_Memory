"""The greedy rows on the tiny random model: the ids are the plain most likely continuation (argmax at every step),
batched and single-paper generation give the same ids, the ids decode to the stored text, every stored log
probability is the model's log softmax at the position before its token, the sum and the mean are those of the
stored values, and the stop token and an empty answer follow the step's one stated rule (greedy/README.md)."""

import math

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.batching import token_ids                          # noqa: E402
from shared_core.llm.generation import Generated, stop_token_ids        # noqa: E402
from shared_core.prompt import open_prompt                              # noqa: E402

from starts_choice.common.decoding import turn_end_ids                  # noqa: E402
from starts_choice.greedy.answers import greedy_rows, scored_row        # noqa: E402
from starts_choice.greedy.results import GREEDY_COLUMNS                 # noqa: E402

PAPERS = [{"paper_id": f"p{i}", "title": t, "year": y} for i, (t, y) in enumerate([
    ("Student Team Learning", 1984), ("Attention Is All You Need", 2017),
    ("One-Dimensional Simulation of Clay Drying", 2000), ("Rapid calculation of fluid trajectories", 1992),
    ("A note on the stability of thin films", 1975)])]
MAX_NEW = 12


@pytest.fixture(scope="module")
def stopping_model(tokenizer, tiny_model):
    """The tiny model with one more stop token in its generation_config: the 4th token of the first paper's plain
    answer, so that answer stops after 3 tokens and the others stop wherever they write it, or run to the limit (the
    plain tiny model never writes its end token within 12 tokens: every answer would be cut)."""
    import copy
    first = greedy_rows(tiny_model, tokenizer, PAPERS[:1], 0, MAX_NEW, batch_size=1)[0]["token_ids"]
    model = copy.deepcopy(tiny_model)
    model.generation_config.eos_token_id = [tokenizer.eos_token_id, first[3]]
    return model


@pytest.fixture(scope="module", params=["plain", "stopping"])
def generated(request, tokenizer, tiny_model):
    """``(model, rows)``: the five papers in batches of 2, on the plain tiny model and on the one with an extra stop."""
    model = tiny_model if request.param == "plain" else request.getfixturevalue("stopping_model")
    return model, greedy_rows(model, tokenizer, PAPERS, 3, MAX_NEW, batch_size=2)


@pytest.fixture(scope="module")
def rows(generated):
    return generated[1]


@pytest.fixture(scope="module")
def model(generated):
    return generated[0]


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits[0].float()


def test_a_row_holds_exactly_the_step_s_columns_in_paper_order(rows):
    assert [r["paper_id"] for r in rows] == [p["paper_id"] for p in PAPERS]
    assert all(set(r) == set(GREEDY_COLUMNS) for r in rows)
    assert all(r["batch_index"] == 3 for r in rows)


def test_the_stopping_model_stops_some_answers_and_cuts_others(tokenizer, stopping_model):
    rows = greedy_rows(stopping_model, tokenizer, PAPERS, 0, MAX_NEW, batch_size=2)
    assert rows[0]["finish_reason"] == "stop" and rows[0]["n_scored"] == 3
    assert {r["finish_reason"] for r in rows} == {"stop", "length"}


def test_greedy_ids_are_the_argmax_at_every_step(rows, tokenizer, model):
    """Really greedy: at each answer position the stored token is the most likely one given the question and the
    tokens before it, and a stopped answer's stop token is the most likely one at its position."""
    for p, r in zip(PAPERS, rows):
        q = token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"]))
        written = r["token_ids"] + ([r["stop_token_id"]] if r["finish_reason"] == "stop" else [])
        logits = _logits(model, q + written)
        assert [int(logits[len(q) - 1 + t].argmax()) for t in range(len(written))] == written


def test_batched_and_single_paper_runs_give_the_same_ids(rows, tokenizer, model):
    single = [greedy_rows(model, tokenizer, [p], 0, MAX_NEW, batch_size=1)[0] for p in PAPERS]
    assert [(r["token_ids"], r["finish_reason"], r["stop_token_id"]) for r in rows] == \
        [(r["token_ids"], r["finish_reason"], r["stop_token_id"]) for r in single]
    for a, b in zip(rows, single):
        assert a["token_logps"] == pytest.approx(b["token_logps"], abs=1e-4)


def test_logp_at_t_is_the_log_softmax_of_the_position_before_token_t(rows, tokenizer, model):
    """The alignment: token_logps[t] = log softmax(logits at question length - 1 + t)[token_ids[t]], computed here with
    one unpadded forward pass; stop_logp is the same at the stop token's position."""
    for p, r in zip(PAPERS, rows):
        q = token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"]))
        stopped = r["finish_reason"] == "stop"
        written = r["token_ids"] + ([r["stop_token_id"]] if stopped else [])
        logps = _logits(model, q + written).log_softmax(-1)
        want = [float(logps[len(q) - 1 + t, tok]) for t, tok in enumerate(written)]
        assert r["token_logps"] == pytest.approx(want[:len(r["token_ids"])], abs=1e-4)
        if stopped:
            assert r["stop_logp"] == pytest.approx(want[-1], abs=1e-4)
        else:
            assert r["stop_logp"] is None and r["stop_token_id"] is None


def test_sum_mean_count_text_and_bounds(rows, tokenizer, model):
    stops = stop_token_ids(model, tokenizer) | turn_end_ids(tokenizer)
    for r in rows:
        assert r["n_scored"] == len(r["token_ids"]) == len(r["token_logps"])
        assert r["logp_sum"] == pytest.approx(sum(r["token_logps"]))
        assert r["logp_mean"] == pytest.approx(sum(r["token_logps"]) / r["n_scored"])
        assert all(math.isfinite(x) and x <= 0 for x in r["token_logps"])
        assert tokenizer.decode(r["token_ids"], skip_special_tokens=True) == r["text"]
        assert not stops & set(r["token_ids"])                       # no stop and no padding after it among the ids
        assert r["finish_reason"] in ("stop", "length")
        assert (r["finish_reason"] == "length") == (r["n_scored"] == MAX_NEW)
        assert r["prompt_tokens"] > 0


def test_padding_never_enters_the_ids(tokenizer, stopping_model):
    """A batch whose questions differ in length is padded on the left, and a row that stopped early is padded after
    its stop token while the other runs on; each row's ids are those of its run alone, without a pad token."""
    short, long = {"paper_id": "s", "title": "X", "year": 2000}, {"paper_id": "l", "title": "A " * 40 + "title", "year": 2000}
    batch = [PAPERS[0], short, long]                               # PAPERS[0] stops after 3 tokens on this model
    both = greedy_rows(stopping_model, tokenizer, batch, 0, MAX_NEW, batch_size=3)
    alone = [greedy_rows(stopping_model, tokenizer, [p], 0, MAX_NEW, batch_size=1)[0] for p in batch]
    assert both[0]["finish_reason"] == "stop" and both[0]["n_scored"] == 3
    assert [r["token_ids"] for r in both] == [r["token_ids"] for r in alone]
    pad = tokenizer.pad_token_id
    assert all(pad not in r["token_ids"] for r in both)


def test_an_empty_answer_stores_no_ids_sum_zero_mean_null_and_its_stop_logp(tokenizer, tiny_model):
    """The model wrote the stop token first: ids and log probabilities empty, n_scored 0, logp_sum 0.0 (the sum over no
    token), logp_mean null (no token to average over), stop_logp the stop token's own log probability."""
    p = PAPERS[0]
    q = token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"]))
    stop = sorted(turn_end_ids(tokenizer))[0]
    r = scored_row(tiny_model, tokenizer, [(p, q, Generated("", [], "stop", stop))], 0, batch_size=1)[0]
    assert (r["text"], r["token_ids"], r["token_logps"], r["n_scored"], r["logp_sum"], r["logp_mean"]) == ("", [], [], 0, 0.0, None)
    assert r["stop_logp"] == pytest.approx(float(_logits(tiny_model, q + [stop]).log_softmax(-1)[len(q) - 1, stop]), abs=1e-4)


def test_a_cut_answer_has_no_stop_logp_and_a_length_answer_without_tokens_is_refused(tokenizer, tiny_model):
    p = PAPERS[0]
    q = token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"]))
    with pytest.raises(ValueError, match="no token"):
        scored_row(tiny_model, tokenizer, [(p, q, Generated("", [], "length", None))], 0, batch_size=1)
    with pytest.raises(ValueError, match="stop token"):
        scored_row(tiny_model, tokenizer, [(p, q, Generated("", [], "stop", None))], 0, batch_size=1)

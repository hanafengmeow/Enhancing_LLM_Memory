"""The two pools: the gold-free view is enforced, the ordinary pool keeps the stored samples as generated, every start
is forced and continued greedily, and both pools give candidates of the same keys."""

import pytest

from shared_core.llm.batching import token_ids
from shared_core.llm.generation import stop_token_ids
from shared_core.prompt import open_prompt

from starts_choice.answer import arms
from starts_choice.answer.cohort import method_view
from starts_choice.answer.generate import continue_rows
from starts_choice.answer.model_profile import turn_end_ids
from starts_choice.answer.results import CANDIDATE_COLUMNS

KEYS = ["pool", "text", "finish_reason", "prompt_tokens", "new_tokens", "start", "sample_index", "token_ids", "stop_token_id"]
ADDED_BY_THE_RUN = {"paper_id", "candidate", "overhead_tokens", "forward_sum", "forward_mean", "score_tokens", "token_logps"}
TOK = lambda text, add_special_tokens=False: {"input_ids": text.split()}       # noqa: E731  (one token a word)


def test_a_candidate_s_keys_and_the_run_s_own_are_the_columns_of_candidates_jsonl():
    assert set(KEYS) | ADDED_BY_THE_RUN == set(CANDIDATE_COLUMNS) and not set(KEYS) & ADDED_BY_THE_RUN


def test_arms_refuse_a_paper_with_its_gold_part():
    with pytest.raises(ValueError, match="given the gold part"):
        arms.ordinary(None, [{"paper_id": "p", "gold": {}}], 1)
    with pytest.raises(ValueError, match="given the gold part"):
        arms.starts(None, None, [{"paper_id": "p", "gold": {}}], 1, 8, 2)


def test_ordinary_keeps_the_samples_as_generated(monkeypatch, input_rows):
    """Paper p1's first 3 stored samples (5, 6 and 7 tokens), the third one cut at the token limit: the texts and finish
    reasons as stored, the end-of-turn token counted only after an answer that stopped by itself."""
    monkeypatch.setattr(arms, "open_prompt", lambda tokenizer, title, year: "q q q")
    paper = method_view(input_rows()[0])
    paper["ordinary_samples"][2]["finish_reason"] = "length"
    c = arms.ordinary(TOK, [paper], 3)["p1"]
    assert c["overhead_tokens"] == 0
    assert [x["text"] for x in c["candidates"]] == ["Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong"]
    assert [x["finish_reason"] for x in c["candidates"]] == ["stop", "stop", "length"]
    assert [x["new_tokens"] for x in c["candidates"]] == [6, 7, 7]      # 5, 6, 7 stored tokens; + the end token after a stop
    assert all(list(x) == KEYS and x["pool"] == "ordinary" and x["prompt_tokens"] == 3 for x in c["candidates"])
    assert all(x["start"] is None and x["token_ids"] is None and x["stop_token_id"] is None for x in c["candidates"])  # the stored samples hold no ids
    assert [x["sample_index"] for x in c["candidates"]] == [0, 1, 2]


def test_ordinary_keeps_an_empty_sample_and_the_papers_order(monkeypatch, input_rows):
    """An empty stored sample is a candidate like any other (paper p4's fourth); the pools come back in the papers'
    order, each paper cut to its first n samples."""
    monkeypatch.setattr(arms, "open_prompt", lambda tokenizer, title, year: f"q {title}")
    papers = [method_view(p) for p in reversed(input_rows()[:4])]
    got = arms.ordinary(TOK, papers, 4)
    assert list(got) == ["p4", "p3", "p2", "p1"] and all(len(v["candidates"]) == 4 for v in got.values())
    assert [x["text"] for x in got["p4"]["candidates"]] == ["Pat Guess", "Sam Guess", "Hal Young", ""]
    assert got["p4"]["candidates"][3]["new_tokens"] == 8 + 1                    # sample 3: 5 + 3 stored tokens, and the end token
    assert got["p4"]["candidates"][0]["prompt_tokens"] == len("q Rapid calculation of fluid trajectories".split())
    assert [x["text"] for x in arms.ordinary(TOK, papers, 1)["p2"]["candidates"]] == ["Max Other"]


def test_ordinary_refuses_a_paper_with_too_few_stored_samples(monkeypatch, input_rows):
    monkeypatch.setattr(arms, "open_prompt", lambda tokenizer, title, year: "q")
    paper = method_view(input_rows()[0])
    with pytest.raises(ValueError, match="p1: 4 stored samples, 5 asked"):
        arms.ordinary(TOK, [paper], 5)
    with pytest.raises(ValueError, match="p1: 0 stored samples, 1 asked"):      # an input built for the starts pool only
        arms.ordinary(TOK, [{**paper, "ordinary_samples": []}], 1)


def test_starts_force_each_first_token_and_continue_greedily(tokenizer, tiny_model, input_rows):
    torch = pytest.importorskip("torch")
    papers = [method_view(p) for p in input_rows()[:3]]
    got = arms.starts(tiny_model, tokenizer, papers, 3, 8, batch_size=4)
    assert list(got) == ["p1", "p2", "p3"]
    for p in papers:
        q = token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"]))
        pool = got[p["paper_id"]]
        assert pool["overhead_tokens"] == len(q) and len(pool["candidates"]) == 3
        for c in pool["candidates"]:
            assert list(c) == KEYS and c["pool"] == "starts" and c["sample_index"] is None
            assert c["token_ids"][0] == c["start"]["token_id"]
            assert tokenizer.decode(c["token_ids"], skip_special_tokens=True) == c["text"]
            assert len(c["token_ids"]) == c["new_tokens"] - (c["finish_reason"] == "stop")   # the end token: counted, not stored
            if c["finish_reason"] == "stop":                     # the end token it stopped at is recorded
                assert c["stop_token_id"] in stop_token_ids(tiny_model, tokenizer) | turn_end_ids(tokenizer)
            else:
                assert c["stop_token_id"] is None
            assert c["prompt_tokens"] == len(q) + 1 and 1 <= c["new_tokens"] <= 8 + (c["finish_reason"] == "stop")
            forced = tiny_model.generate(input_ids=torch.tensor([q + [c["start"]["token_id"]]]), max_new_tokens=7,
                                         do_sample=False, temperature=None, top_p=None, top_k=None,
                                         pad_token_id=tokenizer.pad_token_id)[0, len(q):].tolist()
            alone = tokenizer.decode(forced, skip_special_tokens=True)
            assert c["text"] == alone or c["finish_reason"] == "stop" and alone.startswith(c["text"])
        assert len({c["start"]["token_id"] for c in pool["candidates"]}) == 3
        ranks = [c["start"]["rank"] for c in pool["candidates"]]
        assert ranks == sorted(ranks)                                           # by probability, the most likely start first


def test_the_first_start_is_the_model_s_greedy_answer(tokenizer, tiny_model, input_rows):
    """Candidate 0 is forced to the most likely first token, so when that token is the most likely of the whole
    vocabulary (rank 1) its text is the plain greedy answer to the open question, token for token."""
    papers = [method_view(p) for p in input_rows()[:3]]
    got = arms.starts(tiny_model, tokenizer, papers, 2, 6, batch_size=2)
    rows = [token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"])) for p in papers]
    greedy = continue_rows(tiny_model, tokenizer, rows, 6, batch_size=2)
    first = [got[p["paper_id"]]["candidates"][0] for p in papers]
    assert any(c["start"]["rank"] == 1 for c in first)                          # else nothing below is checked
    for c, g in zip(first, greedy):
        if c["start"]["rank"] == 1:
            assert (c["text"], c["token_ids"], c["finish_reason"]) == (g.text, g.token_ids, g.finish_reason)

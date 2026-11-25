"""The two pools: the gold-free view is enforced, the ordinary pool keeps the stored samples as generated, and every
start is forced and continued greedily."""

import pytest

from shared_core.llm.batching import token_ids
from shared_core.prompt import open_prompt

from starts_choice.answer import arms
from starts_choice.answer.cohort import method_view


def test_arms_refuse_a_paper_with_its_gold_part():
    with pytest.raises(ValueError, match="given the gold part"):
        arms.ordinary(None, [{"paper_id": "p", "gold": {}}], 1)
    with pytest.raises(ValueError, match="given the gold part"):
        arms.starts(None, None, [{"paper_id": "p", "gold": {}}], 1, 8, 2)


def test_ordinary_keeps_the_samples_as_generated(monkeypatch, input_rows):
    monkeypatch.setattr(arms, "open_prompt", lambda tokenizer, title, year: "q q q")
    tok = lambda text, add_special_tokens=False: {"input_ids": text.split()}       # noqa: E731
    paper = method_view(input_rows()[0])
    paper["ordinary_samples"][2]["finish_reason"] = "length"
    c = arms.ordinary(tok, [paper], 3)["p1"]
    assert c["overhead_tokens"] == 0 and [x["text"] for x in c["candidates"]] == ["Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong"]
    assert [x["finish_reason"] for x in c["candidates"]] == ["stop", "stop", "length"]
    assert [x["new_tokens"] for x in c["candidates"]] == [6, 7, 7]             # 5, 6, 7 stored tokens; + the end token after a stop
    assert all(x["prompt_tokens"] == 3 and x["arm"] == "ordinary" and x["start"] is None and x["cue"] is None for x in c["candidates"])
    assert [x["sample_index"] for x in c["candidates"]] == [0, 1, 2] and all("token_ids" not in x for x in c["candidates"])
    with pytest.raises(ValueError, match="4 stored samples, 5 asked"):
        arms.ordinary(tok, [paper], 5)


def test_starts_force_each_first_token_and_continue_greedily(tokenizer, tiny_model, input_rows):
    papers = [method_view(p) for p in input_rows()[:3]]
    got = arms.starts(tiny_model, tokenizer, papers, 3, 8, batch_size=4)
    assert list(got) == ["p1", "p2", "p3"]
    for p in papers:
        q = token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"]))
        pool = got[p["paper_id"]]
        assert pool["overhead_tokens"] == len(q) and len(pool["candidates"]) == 3
        for c in pool["candidates"]:
            assert c["arm"] == "starts" and c["cue"] is None and "sample_index" not in c
            assert list(c) == ["arm", "text", "finish_reason", "prompt_tokens", "new_tokens", "start", "cue", "token_ids"]
            assert c["token_ids"][0] == c["start"]["token_id"] and tokenizer.decode(c["token_ids"], skip_special_tokens=True) == c["text"]
            assert len(c["token_ids"]) == c["new_tokens"] - (c["finish_reason"] == "stop")     # the end token is counted, not stored
            assert c["prompt_tokens"] == len(q) + 1 and 1 <= c["new_tokens"] <= 8 + (c["finish_reason"] == "stop")
            forced = tiny_model.generate(input_ids=__import__("torch").tensor([q + [c["start"]["token_id"]]]), max_new_tokens=7,
                                         do_sample=False, temperature=None, top_p=None, top_k=None,
                                         pad_token_id=tokenizer.pad_token_id)[0, len(q):].tolist()
            alone = tokenizer.decode(forced, skip_special_tokens=True)
            assert c["text"] == alone or c["finish_reason"] == "stop" and alone.startswith(c["text"])
        assert len({c["start"]["token_id"] for c in pool["candidates"]}) == 3

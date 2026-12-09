"""The judge step on real answer and greedy runs of the tiny model: every candidate labelled as rules.label says, the
rows in the run's text order, and a partial upstream refused."""

import gzip
import json

import pytest

pytest.importorskip("torch")

from shared_core.common.config import ConfigError                       # noqa: E402
from shared_core.common.runs import UpstreamError, read_run_card        # noqa: E402

from popqa.answer.pipeline import run_answer                             # noqa: E402
from popqa.greedy.pipeline import run_greedy                             # noqa: E402
from popqa.judge.pipeline import run_judge                               # noqa: E402
from popqa.judge.results import VERDICTS_FILE, load_verdicts             # noqa: E402
from popqa.judge.rules import label                                      # noqa: E402

ANSWER = dict(description="t", step="answer", model="qwen3-32b", prompt="open_question.json", tag="a", n_candidates=3,
              batch_size=2, max_new_tokens=4)
GREEDY = dict(description="t", step="greedy", model="qwen3-32b", prompt="open_question.json", tag="g", batch_size=2,
              max_new_tokens=4)
JUDGE = dict(description="t", step="judge", model="qwen3-32b", tag="j", source_step="answer", source_tag="a-smoke4",
             source_shards=2, labeller="rules")


def rows_of(run_dir):
    with gzip.open(run_dir / (VERDICTS_FILE + ".gz"), "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


@pytest.fixture
def answered(inputs, exp_file, tiny_model, tokenizer):
    """The two shards of an answer run on 4 smoke texts (tag a-smoke4.shard1of2, .shard2of2)."""
    return [run_answer(exp_file("answer_t.yaml", ANSWER), limit=4, shard=(k, 2), model=tiny_model, tokenizer=tokenizer)
            for k in (1, 2)]


def test_every_candidate_is_labelled_by_the_rules_in_the_run_s_order(answered, exp_file):
    run = run_judge(exp_file("judge_t.yaml", JUDGE))
    rows = rows_of(run)
    cands = {}
    for shard in answered:
        with gzip.open(shard / "candidates.jsonl.gz", "rt", encoding="utf-8") as f:
            for r in map(json.loads, f):
                cands[r["text_id"]] = [c["text"] for c in r["candidates"]]
    from popqa.common.answer_run import run_texts
    assert [r["text_id"] for r in rows] == [t["text_id"] for t in run_texts(4, None)]
    for r in rows:
        assert r["labels"] == [label(t)[0] for t in cands[r["text_id"]]]
        assert r["answers"] == [label(t)[1] for t in cands[r["text_id"]]] and r["how"] == ["rule"] * 3
    card = read_run_card(run)
    assert card["status"] == "complete" and sum(card["label_counts"].values()) == 12
    assert len(card["upstream_runs"]) == 2 and load_verdicts(run).keys() == {r["text_id"] for r in rows}


def test_a_greedy_run_is_judged_one_reply_a_text(inputs, exp_file, tiny_model, tokenizer):
    run_greedy(exp_file("greedy_t.yaml", GREEDY), limit=3, model=tiny_model, tokenizer=tokenizer)
    rows = rows_of(run_judge(exp_file("judge_g.yaml", {**JUDGE, "tag": "jg", "source_step": "greedy",
                                                       "source_tag": "g-smoke3", "source_shards": 1})))
    assert len(rows) == 3 and all(r["n_candidates"] == 1 for r in rows)


def test_a_missing_shard_is_refused(answered, exp_file):
    import shutil
    shutil.rmtree(answered[1])
    with pytest.raises(UpstreamError, match="exactly one"):
        run_judge(exp_file("judge_t.yaml", JUDGE))


def test_a_shard_count_that_does_not_fit_is_refused(answered, exp_file):
    with pytest.raises(UpstreamError):
        run_judge(exp_file("judge_t.yaml", {**JUDGE, "source_shards": 3}))


@pytest.mark.parametrize("change,match", [({"labeller": "openrouter"}, "labeller"), ({"source_step": "sample"}, "source_step"),
                                          ({"source_shards": 0}, "at least 1")])
def test_a_bad_experiment_file_is_refused(inputs, exp_file, change, match):
    with pytest.raises(ConfigError, match=match):
        run_judge(exp_file("judge_t.yaml", {**JUDGE, **change}))

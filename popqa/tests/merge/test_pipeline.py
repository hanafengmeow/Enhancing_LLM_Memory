"""The merge step on a real judge run of the tiny model's forced starts: one row per text, the options options_of
gives, counted in run.json; a missing judge run refused."""

import gzip
import json

import pytest

pytest.importorskip("torch")

from shared_core.common.config import ConfigError                      # noqa: E402
from shared_core.common.runs import UpstreamError, read_run_card        # noqa: E402

from popqa.answer.pipeline import run_answer                             # noqa: E402
from popqa.judge.pipeline import run_judge                               # noqa: E402
from popqa.judge.results import load_verdicts                            # noqa: E402
from popqa.merge.options import options_of                               # noqa: E402
from popqa.merge.pipeline import first_of, run_merge                     # noqa: E402
from popqa.merge.results import OPTIONS_FILE, load_options               # noqa: E402

ANSWER = dict(description="t", step="answer", model="qwen3-32b", prompt="open_question.json", tag="a", n_candidates=3,
              batch_size=2, max_new_tokens=4)
JUDGE = dict(description="t", step="judge", model="qwen3-32b", tag="j", source_step="answer", source_tag="a-smoke4",
             source_shards=1, labeller="rules", rules_tag=None, review_batch=None)
MERGE = dict(description="t", step="merge", model="qwen3-32b", tag="m", judge_tag="j", first_candidates="all")


def test_one_row_per_text_with_its_options(inputs, exp_file, tiny_model, tokenizer):
    run_answer(exp_file("answer_t.yaml", ANSWER), limit=4, model=tiny_model, tokenizer=tokenizer)
    judge = run_judge(exp_file("judge_t.yaml", JUDGE))
    run = run_merge(exp_file("merge_t.yaml", MERGE))
    rows = [json.loads(l) for l in gzip.open(run / (OPTIONS_FILE + ".gz"), "rt")]
    verdicts = load_verdicts(judge)
    assert [r["text_id"] for r in rows] == list(verdicts) and rows == [options_of(v) for v in verdicts.values()]
    card = read_run_card(run)
    assert card["status"] == "complete" and sum(card["options_per_text"].values()) == 4
    assert load_options(run).keys() == verdicts.keys()


def test_the_first_candidates_only_and_their_setting_recorded(inputs, exp_file, tiny_model, tokenizer):
    """The user, 2026-12-14: groups of the first 8 and 16 starts beside all; here the first 2 of the tiny run's 3."""
    run_answer(exp_file("answer_t.yaml", ANSWER), limit=4, model=tiny_model, tokenizer=tokenizer)
    judge = run_judge(exp_file("judge_t.yaml", JUDGE))
    run = run_merge(exp_file("merge_t.yaml", {**MERGE, "tag": "m2", "first_candidates": 2}))
    rows = [json.loads(l) for l in gzip.open(run / (OPTIONS_FILE + ".gz"), "rt")]
    assert rows == [options_of(v, 2) for v in load_verdicts(judge).values()]
    assert all(r["n_candidates"] == 2 and all(c < 2 for o in r["options"] for c in o["candidates"]) for r in rows)
    assert read_run_card(run)["settings"]["first_candidates"] == 2
    assert "first_candidates" not in read_run_card(run_merge(exp_file("merge_t.yaml", MERGE)))["settings"]


@pytest.mark.parametrize("bad", [0, -1, True, "8", 2.0])
def test_a_bad_first_candidates_is_refused(bad):
    with pytest.raises(ConfigError, match="first_candidates"):
        first_of(bad)


def test_a_missing_judge_run_is_refused(inputs, exp_file):
    with pytest.raises(UpstreamError, match="exactly one"):
        run_merge(exp_file("merge_t.yaml", MERGE))

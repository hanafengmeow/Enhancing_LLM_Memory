"""The merge step on a real judge run of the tiny model's forced starts: one row per text, the options options_of
gives, counted in run.json; a missing judge run refused."""

import gzip
import json

import pytest

pytest.importorskip("torch")

from shared_core.common.runs import UpstreamError, read_run_card        # noqa: E402

from popqa.answer.pipeline import run_answer                             # noqa: E402
from popqa.judge.pipeline import run_judge                               # noqa: E402
from popqa.judge.results import load_verdicts                            # noqa: E402
from popqa.merge.options import options_of                               # noqa: E402
from popqa.merge.pipeline import run_merge                               # noqa: E402
from popqa.merge.results import OPTIONS_FILE, load_options               # noqa: E402

ANSWER = dict(description="t", step="answer", model="qwen3-32b", prompt="open_question.json", tag="a", n_candidates=3,
              batch_size=2, max_new_tokens=4)
JUDGE = dict(description="t", step="judge", model="qwen3-32b", tag="j", source_step="answer", source_tag="a-smoke4",
             source_shards=1, labeller="rules", rules_tag=None, review_batch=None)
MERGE = dict(description="t", step="merge", model="qwen3-32b", tag="m", judge_tag="j")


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


def test_a_missing_judge_run_is_refused(inputs, exp_file):
    with pytest.raises(UpstreamError, match="exactly one"):
        run_merge(exp_file("merge_t.yaml", MERGE))

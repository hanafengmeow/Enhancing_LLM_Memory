"""The whole forced-starts chain on the tiny model and the real input files, 6 smoke texts: greedy and answer (GPU
steps), judge by rules (both), merge, choose (GPU), evaluate. One row per question of the smoke texts, its scores as
tables.question_row gives them, the summary written; a choose run that does not fit the merge run refused."""

import csv
import gzip
import json

import pytest

pytest.importorskip("torch")

from shared_core.common.runs import UpstreamError, read_run_card        # noqa: E402

from popqa.answer.pipeline import run_answer                             # noqa: E402
from popqa.choose.pipeline import run_choose                             # noqa: E402
from popqa.common.answer_run import run_texts                            # noqa: E402
from popqa.evaluate.pipeline import run_evaluate                         # noqa: E402
from popqa.evaluate.results import QUESTIONS_FILE, SUMMARY_COLUMNS, SUMMARY_FILE   # noqa: E402
from popqa.greedy.pipeline import run_greedy                             # noqa: E402
from popqa.judge.pipeline import run_judge                               # noqa: E402
from popqa.merge.pipeline import run_merge                               # noqa: E402

M = dict(description="t", model="qwen3-32b")
P = dict(prompt="open_question_combined_outside.json", batch_size=4, max_new_tokens=4)


@pytest.fixture
def chain(inputs, exp_file, tiny_model, tokenizer):
    kw = dict(model=tiny_model, tokenizer=tokenizer)
    run_greedy(exp_file("g.yaml", {**M, **P, "step": "greedy", "tag": "g"}), limit=6, **kw)
    run_answer(exp_file("a.yaml", {**M, **P, "step": "answer", "tag": "a", "n_candidates": 4}), limit=6, **kw)
    run_judge(exp_file("jg.yaml", {**M, "step": "judge", "tag": "jg", "source_step": "greedy", "source_tag": "g-smoke6",
                                   "source_shards": 1, "labeller": "rules", "rules_tag": None, "review_batch": None}))
    run_judge(exp_file("ja.yaml", {**M, "step": "judge", "tag": "ja", "source_step": "answer", "source_tag": "a-smoke6",
                                   "source_shards": 1, "labeller": "rules", "rules_tag": None, "review_batch": None}))
    run_merge(exp_file("m.yaml", {**M, "step": "merge", "tag": "m", "judge_tag": "ja", "first_candidates": "all"}))
    return exp_file, kw


EVAL = dict(description="t", step="evaluate", model="qwen3-32b", tag="e", greedy_tag="g-smoke6", greedy_shards=1,
            greedy_judge_tag="jg", answer_tag="a-smoke6", answer_shards=1, merge_tag="m", choose_tag="c", choose_shards=2, n_boot=100, seed=1)


def test_the_whole_chain_scores_every_question_of_the_smoke_texts(chain):
    exp_file, kw = chain
    for k in (1, 2):
        run_choose(exp_file("c.yaml", {**M, "step": "choose", "tag": "c", "merge_tag": "m", "n_orders": 4, "seed": 42,
                                       "margin_tokens": 2, "batch_size": 4}), shard=(k, 2), **kw)
    run = run_evaluate(exp_file("e.yaml", EVAL))
    rows = [json.loads(l) for l in gzip.open(run / (QUESTIONS_FILE + ".gz"), "rt")]
    qids = [q for t in run_texts(6, None) for q in t["qids"]]
    assert sorted(r["qid"] for r in rows) == sorted(qids)
    for r in rows:
        assert r["greedy_main_text"] in (0.0, 1.0) and 0.0 <= r["method_main_answer"] <= 1.0
    with open(run / SUMMARY_FILE, encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert table and list(table[0]) == list(SUMMARY_COLUMNS)
    assert read_run_card(run)["written"] == {"evaluate": len(qids)}


def test_a_choose_run_that_does_not_fit_the_merge_run_is_refused(chain):
    exp_file, kw = chain
    run_choose(exp_file("c.yaml", {**M, "step": "choose", "tag": "c", "merge_tag": "m", "n_orders": 4, "seed": 42,
                                   "margin_tokens": 2, "batch_size": 4}), **kw)
    with pytest.raises(UpstreamError):
        run_evaluate(exp_file("e.yaml", EVAL))           # the evaluate file names 2 shards; the run has 1


CHOOSE = dict(description="t", step="choose", model="qwen3-32b", tag="c", merge_tag="m", n_orders=4, seed=42,
              margin_tokens=2, batch_size=4)


def test_the_counts_and_positions_are_written(chain):
    exp_file, kw = chain
    for k in (1, 2):
        run_choose(exp_file("c.yaml", CHOOSE), shard=(k, 2), **kw)
    run = run_evaluate(exp_file("e.yaml", EVAL))
    from popqa.evaluate.results import COUNTS_COLUMNS, COUNTS_FILE, POSITIONS_COLUMNS, POSITIONS_FILE
    with open(run / COUNTS_FILE, encoding="utf-8") as f:
        assert list(csv.DictReader(f).fieldnames) == list(COUNTS_COLUMNS)
    with open(run / POSITIONS_FILE, encoding="utf-8") as f:
        assert list(csv.DictReader(f).fieldnames) == list(POSITIONS_COLUMNS)


def test_a_judge_run_of_another_run_is_refused(chain):
    """Code review P2-1: the answer run's judge named as the greedy run's is refused."""
    exp_file, kw = chain
    for k in (1, 2):
        run_choose(exp_file("c.yaml", CHOOSE), shard=(k, 2), **kw)
    with pytest.raises(UpstreamError, match="judged"):
        run_evaluate(exp_file("e.yaml", {**EVAL, "greedy_judge_tag": "ja"}))


def test_choose_shards_with_other_settings_are_refused(chain):
    """Code review P2-1: shards asked with another number of orders and seed do not make one run."""
    exp_file, kw = chain
    run_choose(exp_file("c1.yaml", CHOOSE), shard=(1, 2), **kw)
    run_choose(exp_file("c2.yaml", {**CHOOSE, "n_orders": 2, "seed": 7}), shard=(2, 2), **kw)
    with pytest.raises(UpstreamError, match="differ"):
        run_evaluate(exp_file("e.yaml", EVAL))


def test_a_choose_run_over_another_merge_run_is_refused(chain):
    """Code review P3 (3): the choose shards must have been asked over this evaluate's merge run."""
    exp_file, kw = chain
    import shutil
    from popqa.merge.pipeline import run_merge
    run_merge(exp_file("m2.yaml", {**M, "step": "merge", "tag": "m2", "judge_tag": "ja", "first_candidates": "all"}))
    for k in (1, 2):
        run_choose(exp_file("c.yaml", {**CHOOSE, "merge_tag": "m2"}), shard=(k, 2), **kw)
    with pytest.raises(UpstreamError, match="merge run"):
        run_evaluate(exp_file("e.yaml", EVAL))


def test_a_merge_run_not_built_from_this_answer_run_is_refused(chain):
    """Code review P3 (4): candidate 0 and the options come from the same answer run."""
    exp_file, kw = chain
    for k in (1, 2):
        run_choose(exp_file("c.yaml", CHOOSE), shard=(k, 2), **kw)
    run_answer(exp_file("a2.yaml", {**M, **P, "step": "answer", "tag": "a2", "n_candidates": 4}), limit=6, **kw)
    with pytest.raises(UpstreamError, match="built from"):
        run_evaluate(exp_file("e.yaml", {**EVAL, "answer_tag": "a2-smoke6"}))

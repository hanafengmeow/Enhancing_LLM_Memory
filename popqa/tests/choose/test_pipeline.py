"""The choose step on the tiny model over a hand-made merge run: one row per (text, order) of every text with 2 or more
options, the prompt and the written answer as greedy decoding of that prompt gives it, the token limit per text, a
stopped run continued to the same rows, shards covering the texts once; texts with fewer options are not asked."""

import gzip
import json

import pytest

pytest.importorskip("torch")

from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, write_run_card   # noqa: E402
from shared_core.llm.batching import token_ids                                               # noqa: E402

from popqa.choose import pipeline                                         # noqa: E402
from popqa.choose.pipeline import run_choose                              # noqa: E402
from popqa.choose.question import orders, question_prompt                 # noqa: E402
from popqa.choose.results import CHOICE_COLUMNS, CHOICES_FILE             # noqa: E402
from popqa.common.answer_run import run_texts                             # noqa: E402
from popqa.common.decoding import continue_rows                           # noqa: E402
from popqa.merge.results import OPTIONS_FILE                              # noqa: E402

CHOOSE = dict(description="t", step="choose", model="qwen3-32b", tag="c", merge_tag="m", n_orders=4, seed=42,
              margin_tokens=3, batch_size=3)
OPTS = [["Paris", "Lyon", "Nice", "Lille", "Metz"], ["Banjul"], [], ["red", "blue"]]


@pytest.fixture
def merged(inputs, data_root):
    """A complete merge run (tag m) over the first 4 texts with the options OPTS."""
    texts = run_texts(None, None)[:4]
    d = data_root / "data" / "runs" / "merge" / "2026-12-09_qwen3-32b_m"
    d.mkdir(parents=True)
    rows = [{"text_id": t["text_id"], "n_candidates": 5, "n_unsure": 0,
             "options": [{"option": i, "text": o, "normal": o.lower(), "candidates": [i], "spellings": [[o, 1]]}
                         for i, o in enumerate(opts)]} for t, opts in zip(texts, OPTS)]
    (d / OPTIONS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_run_card(d, status=COMPLETE, settings={"model": "qwen3-32b", "judge_tag": "j"})   # as every real merge card
    return texts


def rows_of(run):
    return [json.loads(l) for l in gzip.open(run / (CHOICES_FILE + ".gz"), "rt")]


def test_one_row_per_text_and_order_written_as_greedy_decoding_gives_it(merged, exp_file, tiny_model, tokenizer):
    run = run_choose(exp_file("choose_t.yaml", CHOOSE), model=tiny_model, tokenizer=tokenizer)
    rows = rows_of(run)
    assert [(r["text_id"], r["order"]) for r in rows] == \
           [(merged[0]["text_id"], k) for k in range(4)] + [(merged[3]["text_id"], k) for k in range(2)]
    assert all(set(r) == set(CHOICE_COLUMNS) for r in rows)
    for r in rows:
        t = next(t for t in merged if t["text_id"] == r["text_id"])
        opts = [{"option": i, "text": o} for i, o in enumerate(OPTS[merged.index(t)])]
        order = orders(opts, 42, t["text_id"], 4)[r["order"]]
        assert r["shown"] == order["shown"] and r["n_options"] == len(opts)
        cap = max(len(token_ids(tokenizer, o["text"])) for o in opts) + 3
        assert r["max_new_tokens"] == cap
        prompt = token_ids(tokenizer, question_prompt(tokenizer, t["question"], order["texts"]))
        alone = continue_rows(tiny_model, tokenizer, [prompt], cap, 1)[0]
        assert r["token_ids"][:alone.n_tokens] == alone.token_ids[:r["n_tokens"]]
    assert read_run_card(run)["written"] == {"choose": 6}


def test_a_stopped_run_continues_to_the_same_rows(merged, exp_file, tiny_model, tokenizer, monkeypatch):
    whole = rows_of(run_choose(exp_file("choose_t.yaml", CHOOSE), tag="whole", model=tiny_model, tokenizer=tokenizer))
    real, calls = pipeline.continue_rows, []

    def cut(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "continue_rows", cut)
    with pytest.raises(KeyboardInterrupt):
        run_choose(exp_file("choose_t.yaml", CHOOSE), tag="cut", model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "continue_rows", real)
    resumed = rows_of(run_choose(exp_file("choose_t.yaml", CHOOSE), tag="cut", model=tiny_model, tokenizer=tokenizer))
    key = lambda rows: [(r["text_id"], r["order"], r["shown"]) for r in rows]
    assert key(resumed) == key(whole)


def test_shards_split_the_texts_not_their_orders(merged, exp_file, tiny_model, tokenizer):
    parts = [rows_of(run_choose(exp_file("choose_t.yaml", CHOOSE), tag="sh", shard=(k, 2), model=tiny_model,
                                tokenizer=tokenizer)) for k in (1, 2)]
    assert {r["text_id"] for r in parts[0]} == {merged[0]["text_id"]} and {r["text_id"] for r in parts[1]} == {merged[3]["text_id"]}


def test_a_missing_merge_run_is_refused(inputs, exp_file):
    with pytest.raises(UpstreamError):
        run_choose(exp_file("choose_t.yaml", CHOOSE))


def test_a_shard_whose_texts_all_have_fewer_than_2_options_finishes_empty(merged, exp_file, tiny_model, tokenizer):
    """Only the 2 texts with 2 or more options are split over the shards, so shards 3 and 4 of 4 get none: each
    finishes, empty."""
    for k in (3, 4):
        run = run_choose(exp_file("choose_t.yaml", CHOOSE), tag="e", shard=(k, 4), model=tiny_model, tokenizer=tokenizer)
        card = read_run_card(run)
        assert card["status"] == COMPLETE and card["written"] == {"choose": 0} and rows_of(run) == []

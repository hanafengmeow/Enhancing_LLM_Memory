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


# ── the choose-based evaluate rebuilt byte for byte (design 7.3: reading a select run changes evaluate's code, not
# the outputs of a choose-based run). The digests were taken with the code before the select reading was added
# (method-v4 at e274a327, 2026-12-16), on this tiny chain: the data files byte for byte, the README with the run id,
# the commit and the experiment file's path written as placeholders (they differ per run), the settings as JSON. ──

GOLDEN = {"files": ["README.md", "counts.csv", "positions.csv", "questions.jsonl.gz", "run.json", "summary.csv"],
          "questions": "e695755d4221784453f0a38eabdfe60baa333055b8e96864f89503788012ae96",
          "readme": "0a31c7c15116d95d0c78928a80430b06296efc8018b9b7572285456da4ef7c74",
          "settings": "6faa28b23d1d0779b0cf4840c4d328602648037ab319e29fa35e53ce4ecdb277",
          "summary.csv": "0a5ab6c309c6bc62fe078c7e31bc4c07b2c5ccf5d0443e29cd0856627d2bf16d",
          "counts.csv": "a046d77cdb90f037fdbb5bf4e04daadf6582406ff909e395e0b098916e82eb5d",
          "positions.csv": "32aa4a7572de75613f793fb10165e35acb53e7bd3b0be06e9416b9ec48f3845c"}


def _digests(run):
    import hashlib
    card = read_run_card(run)
    readme = (run / "README.md").read_text(encoding="utf-8")
    for k, v in ((card["run_id"], "RUN"), (str(card.get("git_commit")), "COMMIT"),
                 (str((card.get("experiment") or {}).get("file")), "EXPFILE")):
        readme = readme.replace(k, v)
    out = {"files": sorted(p.name for p in run.iterdir()),
           "questions": hashlib.sha256(gzip.open(run / (QUESTIONS_FILE + ".gz")).read()).hexdigest(),
           "readme": hashlib.sha256(readme.encode()).hexdigest(),
           "settings": hashlib.sha256(json.dumps(card["settings"], sort_keys=True).encode()).hexdigest()}
    for name in ("summary.csv", "counts.csv", "positions.csv"):
        out[name] = hashlib.sha256((run / name).read_bytes()).hexdigest()
    return out


def test_a_choose_based_evaluate_is_rebuilt_byte_for_byte(chain):
    exp_file, kw = chain
    for k in (1, 2):
        run_choose(exp_file("c.yaml", CHOOSE), shard=(k, 2), **kw)
    got = _digests(run_evaluate(exp_file("e.yaml", EVAL)))
    assert got == GOLDEN


# ── evaluate reading a select run as the method (design 7.3, 7.4: popqa/select, one pick per PopQA qid) ──

EVAL_SELECT = {k: v for k, v in EVAL.items() if k not in ("choose_tag", "choose_shards")}


def select_run(data_root, pool_ref, drop=0, other_text=False):
    """A complete select run of scheme A (written by hand, every column of select.results) over the PopQA qids of the
    chain's texts: each picks its text's option 0 (none for an empty pool); ``drop`` qids left
    out; ``other_text``: the first pick names a text its option does not have."""
    from shared_core.common.runs import COMPLETE, write_run_card
    from popqa.common.answer_run import inputs_dir
    from popqa.common.questions import POPQA, load_questions, texts
    from popqa.common.upstream import shard_runs as runs_of
    from popqa.merge.results import load_options
    from popqa.select.results import PREDICTION_COLUMNS, PREDICTIONS_FILE, STEP as SELECT
    options = load_options(runs_of("merge", "qwen3-32b", "m", 1)[0])
    qs = [q for q in load_questions(inputs_dir()) if q["source"] == POPQA]
    text_of = {qid: t["text_id"] for t in texts(qs) for qid in t["qids"]}
    rows = []
    for q in qs:
        tid = text_of[q["qid"]]
        if tid not in options:
            continue
        opts = options[tid]["options"]
        rows.append({**{c: None for c in PREDICTION_COLUMNS}, "qid": q["qid"], "text_id": tid, "method": "binary", "k": 8,
                     "n_options": len(opts), "option": opts[0]["option"] if opts else None,
                     "text": opts[0]["text"] if opts else None, "normal": opts[0]["normal"] if opts else None,
                     "guessed": False, "empty_pool": not opts})
    if other_text:
        rows[0]["text"] = rows[0]["text"] + " (another pool)"
    rows = rows[drop:]
    d = data_root / "data" / "runs" / SELECT / "2026-12-16_qwen3-32b_binary-k8-v1-top1-v1"
    d.mkdir(parents=True)
    (d / PREDICTIONS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write_run_card(d, status=COMPLETE, upstream_runs=["recognize/2026-12-16_qwen3-32b_binary-k8-v1"], written={SELECT: len(rows)},
                   settings={"model": "qwen3-32b", "pool": pool_ref, "method": "binary", "k": 8, "policy": "top1", "seed": 42,
                             "scores": "recognize/2026-12-16_qwen3-32b_binary-k8-v1", "shards": 1})
    return f"{SELECT}/{d.name}", rows


def merge_ref():
    from shared_core.common.runs import run_ref
    from popqa.common.upstream import shard_runs as runs_of
    return run_ref(runs_of("merge", "qwen3-32b", "m", 1)[0])


def test_a_select_run_is_scored_as_the_method_with_a_transition_per_qid(chain, data_root):
    from popqa.evaluate.results import TRANSITIONS_COLUMNS, TRANSITIONS_FILE
    from popqa.evaluate.tables import transition
    exp_file, _ = chain
    ref, preds = select_run(data_root, merge_ref())
    run = run_evaluate(exp_file("e.yaml", {**EVAL_SELECT, "tag": "e-select", "select_run": ref}))
    rows = [json.loads(l) for l in gzip.open(run / (QUESTIONS_FILE + ".gz"), "rt")]
    assert sorted(r["qid"] for r in rows) == sorted(p["qid"] for p in preds)           # PopQA's qids only
    by_qid = {p["qid"]: p for p in preds}
    for r in rows:
        p = by_qid[r["qid"]]
        assert r["method_how"] == (["empty_pool"] if p["empty_pool"] else ["scored"])        # a binary select run
        assert r["method_option"] == [p["option"]] and r["method_guessed"] is p["guessed"]
        assert r["method_zero_vote"] == p["zero_vote"]
        assert r["transition"] == transition(r["greedy_main_answer"], r["method_main_answer"])
    with open(run / TRANSITIONS_FILE, encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert list(table[0]) == list(TRANSITIONS_COLUMNS) and {t["method"] for t in table} == {"binary"}
    assert all(t["voted"] == "" for t in table)                       # not a voting method: empty, not zero
    with open(run / SUMMARY_FILE, encoding="utf-8") as f:
        assert {r["side"] for r in csv.DictReader(f)} >= {"method", "fwd_sum", "fwd_mean"}
    card = read_run_card(run)
    assert card["settings"]["select_run"] == ref and "choose_tag" not in card["settings"]
    assert ref in card["upstream_runs"]


def test_a_select_run_over_another_pool_is_refused(chain, data_root):
    exp_file, _ = chain
    ref, _ = select_run(data_root, "merge/2026-12-14_qwen3-32b_starts-first8")
    with pytest.raises(UpstreamError, match="pool"):
        run_evaluate(exp_file("e.yaml", {**EVAL_SELECT, "select_run": ref}))


def test_a_select_run_naming_a_text_its_option_does_not_have_is_refused(chain, data_root):
    exp_file, _ = chain
    ref, _ = select_run(data_root, merge_ref(), other_text=True)
    with pytest.raises((UpstreamError, ValueError)):
        run_evaluate(exp_file("e.yaml", {**EVAL_SELECT, "select_run": ref}))


def test_a_select_run_missing_a_qid_is_refused(chain, data_root):
    """Every PopQA question of the scored texts needs its record; a missing one is an error, never a zero."""
    exp_file, _ = chain
    ref, _ = select_run(data_root, merge_ref(), drop=1)
    with pytest.raises(UpstreamError):
        run_evaluate(exp_file("e.yaml", {**EVAL_SELECT, "select_run": ref}))


def test_an_evaluate_file_names_a_choose_run_or_a_select_run_not_both_nor_neither(chain, data_root):
    from shared_core.common.config import ConfigError
    exp_file, _ = chain
    ref, _ = select_run(data_root, merge_ref())
    with pytest.raises(ConfigError):
        run_evaluate(exp_file("e.yaml", {**EVAL, "select_run": ref}))
    with pytest.raises(ConfigError):
        run_evaluate(exp_file("e.yaml", EVAL_SELECT))


def _scoped_chain(exp_file, kw, greedy_scope, answer_scope):
    """The chain of another model with the greedy and answer runs asked over the scopes given; returns the evaluate file."""
    m = "qwen3-14b"
    run_greedy(exp_file("g.yaml", {**M, **P, "step": "greedy", "tag": "g"}), limit=6, model_key=m, scope=greedy_scope, **kw)
    run_answer(exp_file("a.yaml", {**M, **P, "step": "answer", "tag": "a", "n_candidates": 4}), limit=6, model_key=m,
               scope=answer_scope, **kw)
    j = dict(M, step="judge", source_shards=1, labeller="rules", rules_tag=None, review_batch=None)
    run_judge(exp_file("jg.yaml", {**j, "tag": "jg", "source_step": "greedy", "source_tag": "g-smoke6"}), model_key=m, source_shards=1)
    run_judge(exp_file("ja.yaml", {**j, "tag": "ja", "source_step": "answer", "source_tag": "a-smoke6"}), model_key=m, source_shards=1)
    run_merge(exp_file("m.yaml", {**M, "step": "merge", "tag": "m", "judge_tag": "ja", "first_candidates": "all"}), model_key=m)
    return exp_file("e14.yaml", {**EVAL, "model": m})


def test_greedy_and_answer_runs_of_different_scopes_are_refused(inputs, exp_file, tiny_model, tokenizer):
    """The reviewer, 2026-12-17: a greedy run over PopQA's texts and an answer run over all four files are never
    compared."""
    e = _scoped_chain(exp_file, dict(model=tiny_model, tokenizer=tokenizer), "popqa", "all")
    with pytest.raises(UpstreamError, match="scope"):
        run_evaluate(e)


def test_a_popqa_scope_chain_scores_popqa_s_questions_only(inputs, exp_file, tiny_model, tokenizer):
    """Both runs over PopQA's texts: the evaluate run (a choose run of 2 shards over the merge run) scores exactly the
    PopQA qids of those texts and records the scope."""
    kw = dict(model=tiny_model, tokenizer=tokenizer)
    e = _scoped_chain(exp_file, kw, "popqa", "popqa")
    for k in (1, 2):
        run_choose(exp_file("c.yaml", {**M, "model": "qwen3-14b", "step": "choose", "tag": "c", "merge_tag": "m",
                                       "n_orders": 4, "seed": 42, "margin_tokens": 2, "batch_size": 4}), shard=(k, 2), **kw)
    run = run_evaluate(e)
    rows = [json.loads(l) for l in gzip.open(run / (QUESTIONS_FILE + ".gz"), "rt")]
    assert sorted(r["qid"] for r in rows) == sorted(q for t in run_texts(6, None, "popqa") for q in t["qids"])
    assert read_run_card(run)["scope"] == "popqa"

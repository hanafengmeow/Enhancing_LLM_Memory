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
             source_shards=2, labeller="rules", rules_tag=None, review_batch=None)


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
        assert r["answers"] == [[label(t)[1]] if label(t)[1] is not None else [] for t in cands[r["text_id"]]]
        assert r["how"] == ["rule"] * 3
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


def test_the_subagent_labeller_exports_then_imports_a_review(answered, exp_file):
    """The rules run, the export of what it could not settle, answers written as a subagent would, the import."""
    from popqa.judge.pipeline import review_dir, run_export
    from popqa.judge.review import ANSWERS_FILE, MANIFEST
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r", "rules_tag": None, "review_batch": None}))
    sub = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    folder = run_export(exp_file("judge_s.yaml", sub))
    manifest = json.loads((folder / MANIFEST).read_text())
    for n in range(manifest["batches"]):
        lines = [json.loads(l) for l in (folder / f"batch_{n:03d}.jsonl").read_text().splitlines()]
        (folder / ANSWERS_FILE.format(n)).write_text("".join(
            json.dumps({"item": l["item"], "label": "no_answer", "answers": []}) + "\n" for l in lines))
    run = run_judge(exp_file("judge_s.yaml", sub))
    rows = rows_of(run)
    exported = {tuple(x) for x in manifest["items"]}
    for r in rows:
        for i, h in enumerate(r["how"]):
            assert (h == "subagent") == ((r["text_id"], i) in exported)
    card = read_run_card(run)
    assert card["review_counts"]["items"] == len(exported) and card["upstream_runs"]
    assert card["review"]["base_run_checked"] is True and "review scope flagged" in (run / "README.md").read_text()
    assert (run / "review_answers.jsonl.gz").exists() and folder == review_dir({"tag": "s", "model": "qwen3-32b"})
    with pytest.raises(ConfigError, match="already holds"):
        run_export(exp_file("judge_s.yaml", sub))
    assert card["settings"]["review_batch"] == manifest["batch_size"]


def test_a_review_batch_other_than_the_export_s_is_refused(answered, exp_file, monkeypatch):
    from popqa.judge.pipeline import run_export
    from popqa.judge.review import ReviewError
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}))
    sub = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    monkeypatch.setattr("popqa.judge.review.flagged", lambda label, answers: label == "answer")
    _answer_all(run_export(exp_file("judge_s.yaml", sub)), "no_answer", lambda l: [])
    with pytest.raises(ReviewError, match="batches of 5"):
        run_judge(exp_file("judge_s.yaml", {**sub, "review_batch": 7}))


@pytest.mark.parametrize("change", [{"rules_tag": "r"}, {"labeller": "subagent"}, {"labeller": "subagent", "rules_tag": "r",
                                                                                  "review_batch": 0}])
def test_the_labeller_s_keys_must_fit_it(inputs, exp_file, change):
    with pytest.raises(ConfigError):
        run_judge(exp_file("judge_t.yaml", {**JUDGE, "rules_tag": None, "review_batch": None, **change}))


def _answer_all(folder, label, answers_of):
    from popqa.judge.review import ANSWERS_FILE, MANIFEST
    manifest = json.loads((folder / MANIFEST).read_text())
    for n in range(manifest["batches"]):
        lines = [json.loads(l) for l in (folder / f"batch_{n:03d}.jsonl").read_text().splitlines()]
        (folder / ANSWERS_FILE.format(n)).write_text("".join(
            json.dumps({"item": l["item"], "label": label, "answers": answers_of(l)}) + "\n" for l in lines))
    return manifest


def test_a_second_pass_reviews_the_first_in_the_wide_scope(answered, exp_file, monkeypatch):
    """Rules run r, first pass s (scope flagged), second pass w over s (scope wide): w exports only rule answers the wide
    pattern marks, keeps s's subagent verdicts, records its scope; a third pass over w and a manifest of the other scope
    are refused."""
    import re

    from popqa.judge.pipeline import run_export
    from popqa.judge.review import MANIFEST, ReviewError
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}))
    first = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    with monkeypatch.context() as mp:                               # tiny-model text: the first pass reads some answers
        mp.setattr("popqa.judge.review.flagged", lambda label, answers: label == "answer" and len(answers[0]) % 2 == 0)
        _answer_all(run_export(exp_file("judge_s.yaml", first)), "no_answer", lambda l: [])
    s_rows = {r["text_id"]: r for r in rows_of(run_judge(exp_file("judge_s.yaml", first)))}
    assert {h for r in s_rows.values() for h in r["how"]} == {"rule", "subagent"}
    monkeypatch.setattr("popqa.judge.review.WIDE", re.compile(r"."))                    # and the second pass the rest
    second = {**first, "tag": "w", "rules_tag": "s"}
    folder = run_export(exp_file("judge_w.yaml", second))
    manifest = json.loads((folder / MANIFEST).read_text())
    expected = [[tid, i] for tid, r in s_rows.items() for i, (l, h) in enumerate(zip(r["labels"], r["how"]))
                if l == "answer" and h == "rule"]
    assert manifest["scope"] == "wide" and manifest["items"] == expected and expected
    _answer_all(folder, "no_answer", lambda l: [])
    w = run_judge(exp_file("judge_w.yaml", second))
    card = read_run_card(w)
    assert card["review_scope"] == "wide" and card["review_counts"]["items"] == len(expected)
    assert card["review"]["base_run_checked"] is True
    assert "review scope wide" in (w / "README.md").read_text()
    for r in rows_of(w):
        s = s_rows[r["text_id"]]
        for i, h in enumerate(r["how"]):
            if s["how"][i] == "subagent" or [r["text_id"], i] in expected:
                assert h == "subagent"
            else:
                assert (r["labels"][i], r["answers"][i], h) == (s["labels"][i], s["answers"][i], "rule")
    with pytest.raises(ConfigError, match="third review"):
        run_export(exp_file("judge_x.yaml", {**first, "tag": "x", "rules_tag": "w"}))
    other = {**second, "tag": "w2"}
    folder2 = run_export(exp_file("judge_w2.yaml", other))
    _answer_all(folder2, "no_answer", lambda l: [])
    m = json.loads((folder2 / MANIFEST).read_text())
    (folder2 / MANIFEST).write_text(json.dumps({**m, "scope": "flagged"}))
    with pytest.raises(ReviewError, match="scope"):
        run_judge(exp_file("judge_w2.yaml", other))


def test_a_judge_run_of_another_source_is_not_reviewed(answered, exp_file):
    from popqa.judge.pipeline import run_export
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}))
    with pytest.raises(ConfigError, match="not a judge run of"):
        run_export(exp_file("judge_s.yaml", {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r",
                                             "review_batch": 5, "source_tag": "a-smoke4b"}))


def test_an_export_is_imported_only_onto_the_run_it_came_from(answered, exp_file, monkeypatch):
    """Code review of afeabb87: rules_tag edited between export and import to another first-pass run went through;
    the manifest now records the run reviewed and the import refuses any other."""
    from popqa.judge.pipeline import run_export
    from popqa.judge.review import MANIFEST, ReviewError
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}))
    run_judge(exp_file("judge_r2.yaml", {**JUDGE, "tag": "r2"}))
    sub = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    monkeypatch.setattr("popqa.judge.review.flagged", lambda label, answers: label == "answer")
    folder = run_export(exp_file("judge_s.yaml", sub))
    assert json.loads((folder / MANIFEST).read_text())["base_run"].endswith("_qwen3-32b_r")
    _answer_all(folder, "no_answer", lambda l: [])
    with pytest.raises(ReviewError, match="exported from"):
        run_judge(exp_file("judge_s.yaml", {**sub, "rules_tag": "r2"}))


def test_a_manifest_without_its_run_is_imported_and_the_skipped_check_recorded(answered, exp_file, monkeypatch):
    """The first pass's real export predates base_run: it imports, and the run card says the check did not run."""
    from popqa.judge.pipeline import run_export
    from popqa.judge.review import MANIFEST
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}))
    sub = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    monkeypatch.setattr("popqa.judge.review.flagged", lambda label, answers: label == "answer")
    folder = run_export(exp_file("judge_s.yaml", sub))
    m = json.loads((folder / MANIFEST).read_text())
    del m["base_run"], m["scope"]
    (folder / MANIFEST).write_text(json.dumps(m))
    _answer_all(folder, "no_answer", lambda l: [])
    assert read_run_card(run_judge(exp_file("judge_s.yaml", sub)))["review"]["base_run_checked"] is False

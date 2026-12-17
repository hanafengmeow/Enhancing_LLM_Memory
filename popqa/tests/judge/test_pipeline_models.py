"""The judge step on another model's runs (the user, 2026-12-17: PopQA's chain on six more models from the same
experiment files): --model with --source-shards, each model's review apart, the scope carried, and an export that does
not fit the run reviewed refused through the real entry, run_judge. Split from test_pipeline.py by job (its size)."""

import json

import pytest

pytest.importorskip("torch")

from shared_core.common.config import ConfigError                       # noqa: E402
from shared_core.common.runs import UpstreamError, read_run_card        # noqa: E402

from popqa.answer.pipeline import run_answer                             # noqa: E402
from popqa.judge.pipeline import run_judge                               # noqa: E402

from .test_pipeline import ANSWER, JUDGE, _answer_all, answered, rows_of   # noqa: E402,F401  (answered: a fixture)


# Other models (the user, 2026-12-17: PopQA's chain on six more models from the same experiment files). --model replaces
# the file's model and --source-shards its shard count (never the main model's), and each model's review lies apart.

OTHER = "qwen3-14b"


@pytest.fixture
def other_answered(inputs, exp_file, tiny_model, tokenizer):
    """The two shards of an answer run of another model on the same 4 smoke texts and tag (a-smoke4.shard<K>of2)."""
    return [run_answer(exp_file("answer_t.yaml", ANSWER), limit=4, shard=(k, 2), model_key=OTHER, scope="popqa", model=tiny_model,
                       tokenizer=tokenizer) for k in (1, 2)]


@pytest.mark.parametrize("model_key,shards", [(OTHER, None), (None, 2)])
def test_a_model_needs_its_own_shard_count_and_the_count_its_model(inputs, exp_file, model_key, shards):
    with pytest.raises(ConfigError, match="--model and --source-shards"):
        run_judge(exp_file("judge_t.yaml", JUDGE), model_key=model_key, source_shards=shards)


def test_another_model_s_runs_are_judged_with_the_shard_count_given(other_answered, exp_file):
    run = run_judge(exp_file("judge_t.yaml", {**JUDGE, "source_shards": 20}), model_key=OTHER, source_shards=2)
    card = read_run_card(run)
    assert run.name.endswith(f"_{OTHER}_j") and card["settings"]["model"] == OTHER
    assert card["settings"]["source_shards"] == 2 and card["model_override"] == {"file": "qwen3-32b", "command_line": OTHER}
    assert [u.split("_", 2)[1] for u in card["upstream_runs"]] == [OTHER, OTHER]
    with pytest.raises(UpstreamError):                       # the main model has no such answer run here: no fallback
        run_judge(exp_file("judge_t2.yaml", {**JUDGE, "tag": "j2"}))


def test_two_models_reviews_lie_apart_and_each_imports_onto_its_own_run(answered, other_answered, exp_file, monkeypatch):
    """The same tags for both models: the main model's review folder stays data/cache/review/<tag> (its four real
    folders were written so), another model's is data/cache/review/<model>_<tag>; each manifest names its model and the
    run it was exported from, and each import reads its own."""
    from popqa.judge.pipeline import review_dir, run_export
    from popqa.judge.review import MANIFEST
    monkeypatch.setattr("popqa.judge.review.flagged", lambda label, answers: label == "answer")
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}))
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}), model_key=OTHER, source_shards=2)
    sub = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    main = run_export(exp_file("judge_s.yaml", sub))
    other = run_export(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)
    assert main == review_dir({**sub, "model": "qwen3-32b"}) and main.name == "s"
    assert other == review_dir({**sub, "model": OTHER}) and other.name == f"{OTHER}_s" and other.parent == main.parent
    m_main, m_other = (json.loads((f / MANIFEST).read_text()) for f in (main, other))
    assert (m_main["model"], m_other["model"]) == ("qwen3-32b", OTHER)
    assert m_main["base_run"].endswith("_qwen3-32b_r") and m_other["base_run"].endswith(f"_{OTHER}_r")
    _answer_all(main, "no_answer", lambda l: [])
    _answer_all(other, "no_answer", lambda l: [])
    run_main = run_judge(exp_file("judge_s.yaml", sub))
    run_other = run_judge(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)
    assert read_run_card(run_main)["upstream_runs"][0].endswith("_qwen3-32b_r")
    assert read_run_card(run_other)["upstream_runs"][0].endswith(f"_{OTHER}_r")
    assert read_run_card(run_other)["review"]["base_run_checked"] is True


def _other_export(exp_file, monkeypatch):
    from popqa.judge.pipeline import run_export
    monkeypatch.setattr("popqa.judge.review.flagged", lambda label, answers: label == "answer")
    run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}), model_key=OTHER, source_shards=2)
    sub = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    folder = run_export(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)
    _answer_all(folder, "no_answer", lambda l: [])
    return folder, sub


def test_a_review_of_another_model_is_refused(other_answered, exp_file, monkeypatch):
    from popqa.judge.review import MANIFEST, ReviewError
    folder, sub = _other_export(exp_file, monkeypatch)
    m = json.loads((folder / MANIFEST).read_text())
    (folder / MANIFEST).write_text(json.dumps({**m, "model": "qwen3-32b"}))
    with pytest.raises(ReviewError, match="model"):
        run_judge(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)


def test_a_review_of_another_candidate_set_is_refused(other_answered, exp_file, monkeypatch):
    """An item list that is not the selection of the run reviewed (a candidate swapped) is refused."""
    from popqa.judge.review import MANIFEST, ReviewError
    folder, sub = _other_export(exp_file, monkeypatch)
    m = json.loads((folder / MANIFEST).read_text())
    m["items"][0] = [m["items"][0][0], (m["items"][0][1] + 1) % 3]
    (folder / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ReviewError, match="items"):
        run_judge(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)


@pytest.mark.parametrize("field", ["base_run", "model"])
def test_a_review_of_another_model_must_name_its_run_and_model(other_answered, exp_file, monkeypatch, field):
    """Only the main model's first-pass exports predate base_run (and model); for any other model both are required."""
    from popqa.judge.review import MANIFEST, ReviewError
    folder, sub = _other_export(exp_file, monkeypatch)
    m = json.loads((folder / MANIFEST).read_text())
    del m[field]
    (folder / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ReviewError, match=field):
        run_judge(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)


@pytest.mark.parametrize("script,fn", [("run.py", "run_judge"), ("export.py", "run_export")])
def test_the_scripts_pass_the_model_and_the_shard_count_on(monkeypatch, script, fn):
    import importlib.util
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "scripts" / "judge" / script
    spec = importlib.util.spec_from_file_location(f"judge_{fn}_script", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}
    monkeypatch.setattr(mod, fn, lambda exp, **kw: seen.update(exp=exp, **kw))
    mod.main(["--exp", "judge_answer_all_rules2.yaml", "--model", "mistral-small-3.2-24b", "--source-shards", "40"])
    assert (seen["model_key"], seen["source_shards"]) == ("mistral-small-3.2-24b", 40)
    mod.main(["--exp", "judge_answer_all_rules2.yaml"])
    assert (seen["model_key"], seen["source_shards"]) == (None, None)


def test_the_source_scope_is_carried_and_a_review_over_another_scope_refused(other_answered, exp_file, monkeypatch):
    """The reviewer, 2026-12-17: the judge reads the source run with the scope it recorded (PopQA's texts only), writes
    that scope on its card, and a review whose run reviewed holds another scope than the source run is refused."""
    from popqa.common.answer_run import run_texts
    from popqa.judge.pipeline import run_export
    run = run_judge(exp_file("judge_r.yaml", {**JUDGE, "tag": "r"}), model_key=OTHER, source_shards=2)
    assert read_run_card(run)["scope"] == "popqa"
    assert [r["text_id"] for r in rows_of(run)] == [t["text_id"] for t in run_texts(4, None, "popqa")]
    card = json.loads((run / "run.json").read_text())
    del card["scope"]                                          # as if the rules run had read another scope's run
    (run / "run.json").write_text(json.dumps(card))
    sub = {**JUDGE, "tag": "s", "labeller": "subagent", "rules_tag": "r", "review_batch": 5}
    with pytest.raises(ConfigError, match="scope"):
        run_export(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)


@pytest.mark.parametrize("change,match", [
    (lambda ls: [ls[0], {**ls[1], "item": 99}, *ls[2:]], "range"),           # past the manifest's items
    (lambda ls: [{**ls[0], "item": -1}, *ls[1:]], "range"),                  # negative: never a Python index from the end
    (lambda ls: [ls[0], {**ls[1], "item": "1"}, *ls[2:]], "range"),          # not an integer
    (lambda ls: [ls[0], {**ls[1], "item": True}, *ls[2:]], "range"),         # a bool is not an item number
    (lambda ls: [ls[0], {**ls[1], "item": 0}, *ls[2:]], "twice"),            # a duplicate
    (lambda ls: ls[:-1], "missing"),                                          # an item with no batch line
])
def test_bad_batch_lines_are_refused_through_the_judge_run(other_answered, exp_file, monkeypatch, change, match):
    """The reviewer, 2026-12-17: the real entry (run_judge) validates every batch line's item, its type, range and
    one-to-one coverage of the manifest, before any item is looked up; a bad export is a ReviewError, never an
    IndexError or a silent negative index. The batch is rewritten with its sha256 updated (a bad export, not an edit)."""
    from shared_core.common.files import sha256_file
    from popqa.judge.review import BATCH_FILE, MANIFEST, ReviewError
    folder, sub = _other_export(exp_file, monkeypatch)
    m = json.loads((folder / MANIFEST).read_text())
    assert len(m["items"]) >= 3                                # the cases need a batch of at least 3 lines
    f = folder / BATCH_FILE.format(0)
    lines = change([json.loads(l) for l in f.read_text().splitlines()])
    f.write_text("".join(json.dumps(l) + "\n" for l in lines))
    m["sha256"][BATCH_FILE.format(0)] = sha256_file(f)
    (folder / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ReviewError, match=match):
        run_judge(exp_file("judge_s.yaml", sub), model_key=OTHER, source_shards=2)

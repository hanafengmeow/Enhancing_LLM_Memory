"""The greedy step end to end on the tiny random model: one row per paper, the run card, the shards, the resume by
batch, the same command on a complete run, the experiment file's checks, and the seven models' experiment files."""

import json

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, is_finished, read_run_card

from starts_choice.answer.pipeline import load_experiment as load_answer_experiment
from starts_choice.common.decoding import GREEDY
from starts_choice.greedy import pipeline
from starts_choice.greedy.pipeline import load_experiment, run_greedy
from starts_choice.greedy.results import GREEDY_COLUMNS, GREEDY_FILE

pytest.importorskip("torch")

SETTINGS = dict(description="test", step="greedy", model="qwen3-32b", tag="g", papers=["papers_tune.jsonl"],
                max_new_tokens=8, batch_size=4)
MODELS = {"greedy_all_v3.yaml": "qwen3-32b", "greedy_all_v3_qwen14b.yaml": "qwen3-14b",
          "greedy_all_v3_72b.yaml": "qwen2.5-72b", "greedy_all_v3_llama8b.yaml": "llama-3.1-8b",
          "greedy_all_v3_llama70b.yaml": "llama-3.3-70b", "greedy_all_v3_mistral24b.yaml": "mistral-small-3.2-24b",
          "greedy_all_v3_olmo32b.yaml": "olmo-3.1-32b"}


@pytest.fixture
def greedy_exp(tmp_path):
    def write(name="greedy_g.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**SETTINGS, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


def _rows(run):
    return list(iter_jsonl_resume(run / GREEDY_FILE))


@pytest.mark.parametrize("name, model", MODELS.items())
def test_each_model_s_file_has_the_forced_starts_setting(name, model):
    """One file per model (the answer step's way): all 9,108 papers in the answer step's input files and order, and
    the forced starts' answer limit (answer_starts_all_v3*.yaml: 96 tokens) and batch size."""
    exp, starts = load_experiment(name), load_answer_experiment("answer_starts_all_v3.yaml")
    assert exp["model"] == model and exp["tag"] == "greedy-all-v3"
    assert (exp["papers"], exp["max_new_tokens"], exp["batch_size"]) == \
        (starts["papers"], starts["max_new_tokens"], starts["batch_size"]) == \
        (["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"], 96, 32)


def test_a_run_writes_one_row_per_paper_in_input_order_and_completes(inputs, greedy_exp, tokenizer, tiny_model):
    run = run_greedy(greedy_exp(), model=tiny_model, tokenizer=tokenizer)
    rows, card = _rows(run), read_run_card(run)
    assert is_finished(run) and run.name.endswith("_qwen3-32b_g")
    assert [r["paper_id"] for r in rows] == [f"p{i}" for i in range(1, 7)]
    assert all(set(r) == set(GREEDY_COLUMNS) for r in rows)
    assert [r["batch_index"] for r in rows] == [0] * 4 + [1] * 2
    assert card["written"] == {"papers": 6} and card["settings"]["n_papers"] == 6
    assert card["settings"]["decoding"] == GREEDY and card["settings"]["max_new_tokens"] == 8
    assert (run / (GREEDY_FILE + ".gz")).exists() and not (run / GREEDY_FILE).exists()
    assert "| token_logps |" in (run / "README.md").read_text(encoding="utf-8")


def test_the_same_command_on_a_complete_run_does_nothing(inputs, greedy_exp, tokenizer, tiny_model):
    exp = greedy_exp()
    run = run_greedy(exp, limit=3, model=tiny_model, tokenizer=tokenizer)
    before = (run / (GREEDY_FILE + ".gz")).read_bytes()
    assert run_greedy(exp, limit=3) == run and run.name.endswith("_g-smoke3")     # no model needed: nothing to do
    assert (run / (GREEDY_FILE + ".gz")).read_bytes() == before


def test_a_cut_run_resumes_by_batch_and_redoes_a_part_written_batch(inputs, greedy_exp, tokenizer, tiny_model, monkeypatch):
    exp = greedy_exp(batch_size=2)
    calls = []
    real = pipeline.greedy_rows

    def stop_after_two(model, tok, batch, b, *a, **k):
        if b == 2:
            raise KeyboardInterrupt
        calls.append(b)
        return real(model, tok, batch, b, *a, **k)
    monkeypatch.setattr(pipeline, "greedy_rows", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        run_greedy(exp, limit=6, model=tiny_model, tokenizer=tokenizer)
    run = next((inputs / "data" / "runs" / "greedy").iterdir())
    assert not is_finished(run) and len(_rows(run)) == 4
    with open(run / GREEDY_FILE, "a", encoding="utf-8") as f:                    # a torn half row
        f.write('{"paper_id": "p5"')
    monkeypatch.setattr(pipeline, "greedy_rows", real)
    calls.clear()
    run2 = run_greedy(exp, limit=6, model=tiny_model, tokenizer=tokenizer)
    assert run2 == run and is_finished(run)
    fresh = run_greedy(greedy_exp(batch_size=2, tag="fresh"), limit=6, model=tiny_model, tokenizer=tokenizer)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "token_logps"} for r in rows]   # noqa: E731
    assert strip(_rows(run)) == strip(_rows(fresh))


def test_shards_split_the_papers_into_runs_of_their_own(inputs, greedy_exp, tokenizer, tiny_model):
    exp = greedy_exp()
    runs = [run_greedy(exp, shard=(i, 2), model=tiny_model, tokenizer=tokenizer) for i in (1, 2)]
    assert [r.name.split("_", 2)[2] for r in runs] == ["g-s1of2", "g-s2of2"]
    ids = [[r["paper_id"] for r in _rows(run)] for run in runs]
    assert ids == [["p1", "p3", "p5"], ["p2", "p4", "p6"]]
    assert read_run_card(runs[0])["settings"]["shard"] != read_run_card(runs[1])["settings"]["shard"]


def test_another_model_is_asked_in_its_own_template(inputs, greedy_exp, write_rows, input_rows, tokenizer, tiny_model):
    """The inputs' stored question is Qwen3-32B's (placeholders here): another model is asked from title and year."""
    write_rows(inputs / "data" / "inputs" / "papers_tune.jsonl", input_rows())
    run = run_greedy(greedy_exp(model="qwen3-8b"), limit=2, model=tiny_model, tokenizer=tokenizer)
    assert is_finished(run) and run.name.split("_")[1] == "qwen3-8b"


def test_the_inputs_model_refuses_a_stored_question_that_is_not_the_open_question(
        inputs, greedy_exp, write_rows, input_rows, tokenizer, tiny_model):
    write_rows(inputs / "data" / "inputs" / "papers_tune.jsonl", input_rows())
    with pytest.raises(RunConfigError, match="stored question"):
        run_greedy(greedy_exp(), limit=2, model=tiny_model, tokenizer=tokenizer)


def test_other_settings_in_the_same_folder_are_refused(inputs, greedy_exp, tokenizer, tiny_model):
    run_greedy(greedy_exp(), limit=2, model=tiny_model, tokenizer=tokenizer)
    with pytest.raises(RunConfigError):
        run_greedy(greedy_exp(max_new_tokens=9), limit=2, model=tiny_model, tokenizer=tokenizer)


@pytest.mark.parametrize("change, drop, match", [
    ({}, ("batch_size",), "missing keys"), ({"extra": 1}, (), "extra"), ({"step": "answer"}, (), "step"),
    ({"max_new_tokens": 0}, (), "max_new_tokens"), ({"batch_size": True}, (), "batch_size"),
    ({"papers": []}, (), "papers"), ({"papers": ["a.jsonl", "a.jsonl"]}, (), "papers"), ({"tag": " "}, (), "tag"),
    ({"model": "no-such-model"}, (), "no-such-model")])
def test_the_experiment_file_is_checked(greedy_exp, change, drop, match):
    with pytest.raises(ConfigError, match=match):
        load_experiment(greedy_exp(drop=drop, **change))


def test_the_command_line_runs_the_step(inputs, greedy_exp, tokenizer, tiny_model):
    import importlib.util
    from pathlib import Path
    script = Path(__file__).resolve().parents[2] / "scripts" / "greedy" / "run.py"
    spec = importlib.util.spec_from_file_location("greedy_run_script", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run = mod.main(["--exp", str(greedy_exp()), "--limit", "2", "--accept-code-change", "test"], model=tiny_model,
                   tokenizer=tokenizer)
    assert is_finished(run) and run.name.endswith("_g-smoke2") and len(_rows(run)) == 2

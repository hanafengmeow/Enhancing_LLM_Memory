"""pipeline.py (gen_select's sample tests, on popqa's texts): a sampled run cut after one batch and resumed draws
exactly what one uninterrupted run draws (the per-batch seed rule); a stop while the run is completed loses nothing;
a wrong experiment file is refused; the four experiment files of the folder load with the temperatures and seeds the
design names."""

import json

import pytest

pytest.importorskip("torch")

from shared_core.common.files import iter_jsonl_resume      # noqa: E402
from shared_core.common.runs import read_run_card           # noqa: E402

from popqa.common import answer_run                          # noqa: E402
from popqa.common.experiment import EXPERIMENTS_DIR          # noqa: E402
from popqa.common.prompt import open_prompt                  # noqa: E402
from popqa.common.sampling import batch_seed, generate_sampled   # noqa: E402
from popqa.sample import pipeline                            # noqa: E402
from popqa.sample.results import SAMPLE_COLUMNS, SAMPLES_FILE    # noqa: E402

EXP = dict(description="test", step="sample", model="qwen3-32b", prompt="open_question.json", tag="t", n_samples=3, temperature=1.0, top_p=None,
           top_k=None, seed=42, batch_size=4, max_new_tokens=6)
LIMIT = 3


def _exp(tmp_path, **change):
    f = tmp_path / "sample_test.yaml"
    f.write_text(json.dumps({**EXP, **change}), encoding="utf-8")       # JSON is YAML
    return f


def _rows(run_dir):
    return list(iter_jsonl_resume(run_dir / SAMPLES_FILE))


def test_a_run_cut_after_one_batch_and_resumed_draws_what_one_run_draws(inputs, tmp_path, tiny_model, tokenizer, monkeypatch):
    """The seed rule, worked example: 3 texts x 3 samples in batches of 4 rows, text by text, so the batches start at
    (t0, 0), (t1, 1), (t2, 2)."""
    whole = pipeline.run_sample(_exp(tmp_path), limit=LIMIT, tag="whole", model=tiny_model, tokenizer=tokenizer)
    real, calls = pipeline.generate_sampled, []

    def cut_at_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "generate_sampled", cut_at_the_second_batch)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_sample(_exp(tmp_path), limit=LIMIT, tag="resumed", model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "generate_sampled", real)
    resumed = pipeline.run_sample(_exp(tmp_path), limit=LIMIT, tag="resumed", model=tiny_model, tokenizer=tokenizer)

    card = read_run_card(whole)
    assert card["status"] == "complete" and card["written"] == card["expected"] == {"sample": 9}
    settings = card["settings"]
    assert (settings["temperature"], settings["top_p"], settings["top_k"], settings["seed"]) == (1.0, None, None, 42)
    assert settings["generate"]["top_k"] == 0 and settings["seed_rule"] == pipeline.SEED_RULE
    rows = _rows(whole)
    assert all(set(r) == set(SAMPLE_COLUMNS) for r in rows)
    texts = answer_run.run_texts(LIMIT, None)
    ids = [t["text_id"] for t in texts]
    assert [(r["text_id"], r["sample_index"]) for r in rows] == [(t, j) for t in ids for j in range(3)]
    assert [r["batch_index"] for r in rows] == [0] * 4 + [1] * 4 + [2]
    first = {r["batch_index"]: r for r in reversed(rows)}                    # the first row of each batch
    assert [(first[b]["text_id"], first[b]["sample_index"]) for b in (0, 1, 2)] == [(ids[0], 0), (ids[1], 1), (ids[2], 2)]
    assert all(r["batch_seed"] == batch_seed(42, first[r["batch_index"]]["text_id"], first[r["batch_index"]]["sample_index"])
               for r in rows)
    triple = lambda run: [(r["text_id"], r["sample_index"], r["text"]) for r in _rows(run)]  # noqa: E731
    assert triple(resumed) == triple(whole)
    second = [r for r in rows if r["batch_index"] == 1]                      # batch 1 drawn again from its recorded seed
    prompts = {t["text_id"]: open_prompt(tokenizer, t["question"], "open_question.json") for t in texts}
    again = generate_sampled(tiny_model, tokenizer, [prompts[r["text_id"]] for r in second], seed=second[0]["batch_seed"],
                             max_new_tokens=EXP["max_new_tokens"], temperature=EXP["temperature"], top_p=None, top_k=None)
    assert [s.answer.text for s in again] == [r["text"] for r in second]
    assert pipeline.run_sample(_exp(tmp_path), limit=LIMIT, tag="whole", model=tiny_model, tokenizer=tokenizer) == whole


@pytest.mark.parametrize("where", ["before the README", "after the README", "after COMPLETE"])
def test_a_stop_while_the_run_is_completed_loses_no_sampled_answer(where, inputs, tmp_path, tiny_model, tokenizer, monkeypatch):
    """Stopped before the README, after it (before status COMPLETE) and after COMPLETE (before the compression)."""
    real_card = answer_run.write_run_card

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    def stop_at_complete(run_dir, **fields):
        if fields.get("status") == "complete":
            raise KeyboardInterrupt
        return real_card(run_dir, **fields)

    module, target, fake = {"before the README": (pipeline, "run_readme", stop),
                            "after the README": (answer_run, "write_run_card", stop_at_complete),
                            "after COMPLETE": (answer_run, "compress_jsonl", stop)}[where]
    original = getattr(module, target)
    monkeypatch.setattr(module, target, fake)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_sample(_exp(tmp_path), limit=LIMIT, tag=where.replace(" ", "-"), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(module, target, original)
    run = pipeline.run_sample(_exp(tmp_path), limit=LIMIT, tag=where.replace(" ", "-"), model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["status"] == "complete" and len(_rows(run)) == 9
    assert not (run / SAMPLES_FILE).exists()                                  # compressed in the end


@pytest.mark.parametrize("change", [{"seed": 4.2}, {"seed": None}, {"temperature": 0}, {"top_p": 1.5}, {"top_k": 0},
                                    {"n_samples": 0}, {"kind": "sample"}])
def test_a_wrong_sample_experiment_file_is_refused(tmp_path, change):
    with pytest.raises(ValueError):                                     # ConfigError is a ValueError
        pipeline.load_sample_experiment(_exp(tmp_path, **change))


def test_the_four_sample_experiment_files_are_the_designs():
    """The user's choice (2026-12-09): the 4 temperatures of authorship, 100 samples each, authorship's base seeds."""
    files = sorted(EXPERIMENTS_DIR.glob("sample_*.yaml"))
    exps = [pipeline.load_sample_experiment(f) for f in files]
    assert [(e["temperature"], e["seed"], e["n_samples"], e["top_p"], e["top_k"]) for e in exps] == \
           [(0.7, 107, 100, None, None), (1.0, 110, 100, None, None), (1.3, 113, 100, None, None), (1.6, 116, 100, None, None)]
    assert len({e["tag"] for e in exps}) == 4


def test_the_other_experiment_files_of_the_folder_load():
    from popqa.answer.pipeline import load_answer_experiment
    from popqa.common.experiment import load_experiment
    from popqa.greedy.pipeline import KEYS, POSITIVE_INTS
    assert load_answer_experiment(EXPERIMENTS_DIR / "answer_starts_all.yaml")["n_candidates"] == 32
    assert load_experiment(EXPERIMENTS_DIR / "greedy_all.yaml", "greedy", KEYS, POSITIVE_INTS)["max_new_tokens"] == 96

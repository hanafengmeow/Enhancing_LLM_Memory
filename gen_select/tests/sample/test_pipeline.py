"""pipeline.py: a sampled run cut after one batch and resumed draws exactly what one uninterrupted run draws (the
per-batch seed rule); a stop while the run is completed loses nothing."""

import json

import pytest

pytest.importorskip("torch")

from gen_select.common import answer_run  # noqa: E402
from gen_select.common.experiment import EXPERIMENTS_DIR  # noqa: E402
from gen_select.sample import pipeline  # noqa: E402
from gen_select.sample.results import SAMPLES_FILE  # noqa: E402
from gen_select.sample.sampling import batch_seed, generate_sampled  # noqa: E402
from shared_core.common.config import path  # noqa: E402
from shared_core.authorship.papers import load_papers  # noqa: E402
from shared_core.prompt import open_prompt  # noqa: E402
from shared_core.common.files import iter_jsonl_resume  # noqa: E402
from shared_core.common.runs import read_run_card  # noqa: E402

EXP = dict(description="test", step="sample", model="qwen3-32b", tag="t", papers="papers_9108.csv", n_samples=3,
           temperature=1.0, top_p=None, top_k=None, seed=42, batch_size=4, max_new_tokens=6)


def _exp(tmp_path, **change):
    f = tmp_path / "sample_test.yaml"
    f.write_text(json.dumps({**EXP, **change}), encoding="utf-8")       # JSON is YAML
    return f


def _rows(run_dir, name):
    return list(iter_jsonl_resume(run_dir / name))


def test_a_run_cut_after_one_batch_and_resumed_draws_what_one_run_draws(tmp_path, tiny_model, tokenizer, monkeypatch):
    """The decided seed rule (one seed per batch, from the batch's first row), worked example: 3 papers x 3 samples
    in batches of 4 rows, paper by paper, so the batches start at (p0, 0), (p1, 1), (p2, 2)."""
    whole = pipeline.run_sample(_exp(tmp_path), tag="whole", model=tiny_model, tokenizer=tokenizer)
    real, calls = pipeline.generate_sampled, []

    def cut_at_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "generate_sampled", cut_at_the_second_batch)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_sample(_exp(tmp_path), tag="resumed", model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "generate_sampled", real)                  # not undo(): it would drop the data root too
    resumed = pipeline.run_sample(_exp(tmp_path), tag="resumed", model=tiny_model, tokenizer=tokenizer)

    card = read_run_card(whole)
    assert card["status"] == "complete" and card["written"] == card["expected"] == {"sample": 9}
    settings = card["settings"]
    assert (settings["temperature"], settings["top_p"], settings["top_k"], settings["seed"]) == (1.0, None, None, 42)
    assert settings["generate"]["top_k"] == 0 and settings["seed_rule"] == pipeline.SEED_RULE
    assert [f.name for f in whole.iterdir() if "jsonl" in f.name] == [SAMPLES_FILE + ".gz"]   # sampled answers only
    rows = _rows(whole, SAMPLES_FILE)
    papers = [p["paper_id"] for p in load_papers(path("data") / "inputs" / EXP["papers"])]
    assert [(r["paper_id"], r["sample_index"]) for r in rows] == [(p, j) for p in papers for j in range(3)]
    assert [r["batch_index"] for r in rows] == [0] * 4 + [1] * 4 + [2]
    first = {r["batch_index"]: r for r in reversed(rows)}                    # the first row of each batch
    assert [(first[b]["paper_id"], first[b]["sample_index"]) for b in (0, 1, 2)] == [(papers[0], 0), (papers[1], 1), (papers[2], 2)]
    assert all(r["batch_seed"] == batch_seed(42, first[r["batch_index"]]["paper_id"], first[r["batch_index"]]["sample_index"])
               for r in rows)
    triple = lambda run: [(r["paper_id"], r["sample_index"], r["text"]) for r in _rows(run, SAMPLES_FILE)]  # noqa: E731
    assert triple(resumed) == triple(whole)
    second = [r for r in rows if r["batch_index"] == 1]                      # batch 1 drawn again from its recorded seed
    prompts = {p: open_prompt(tokenizer, x["title"], x["year"]) for x in load_papers(path("data") / "inputs" / EXP["papers"])
               for p in [x["paper_id"]]}
    again = generate_sampled(tiny_model, tokenizer, [prompts[r["paper_id"]] for r in second], seed=second[0]["batch_seed"],
                             max_new_tokens=EXP["max_new_tokens"], temperature=EXP["temperature"], top_p=None, top_k=None)
    assert [s.answer.text for s in again] == [r["text"] for r in second]
    assert pipeline.run_sample(_exp(tmp_path), tag="whole", model=tiny_model, tokenizer=tokenizer) == whole   # complete: left as it is


@pytest.mark.parametrize("where", ["before the README", "after the README", "after COMPLETE"])
def test_a_stop_while_the_run_is_completed_loses_no_sampled_answer(where, tmp_path, tiny_model, tokenizer, monkeypatch):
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
        pipeline.run_sample(_exp(tmp_path), tag=where.replace(' ', '-'), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(module, target, original)
    run = pipeline.run_sample(_exp(tmp_path), tag=where.replace(' ', '-'), model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["status"] == "complete" and len(_rows(run, SAMPLES_FILE)) == 9
    assert not (run / SAMPLES_FILE).exists()                                  # compressed in the end


@pytest.mark.parametrize("change", [{"seed": 4.2}, {"seed": None}, {"temperature": 0}, {"top_p": 1.5}, {"top_k": 0},
                                    {"n_samples": 0}, {"kind": "sample"}])
def test_a_wrong_sample_experiment_file_is_refused(tmp_path, change):
    with pytest.raises(ValueError):                                     # ConfigError is a ValueError
        pipeline.load_sample_experiment(_exp(tmp_path, **change))


def test_every_sample_experiment_file_of_the_folder_loads():
    files = sorted(f for f in EXPERIMENTS_DIR.glob("sample_*.yaml")
                   if not f.name.startswith(("sample_convert_", "sample_combine_")))
    assert files and all(pipeline.load_sample_experiment(f)["step"] == "sample" for f in files)

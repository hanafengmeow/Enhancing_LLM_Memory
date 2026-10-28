"""pipeline.py: a sampled run cut after one batch and resumed draws exactly what one uninterrupted run draws (the
per-batch seed rule); a stop while the run is completed loses nothing; a greedy experiment file runs greedy answers
only."""

import json

import pytest

pytest.importorskip("torch")

from gen_select.answer import pipeline  # noqa: E402
from gen_select.answer.results import GREEDY_FILE, SAMPLES_FILE  # noqa: E402
from gen_select.answer.sampling import batch_seed, generate_sampled  # noqa: E402
from shared_core.authorship.papers import load_papers  # noqa: E402
from shared_core.prompt import open_prompt  # noqa: E402
from shared_core.common.files import iter_jsonl_resume  # noqa: E402
from shared_core.common.runs import read_run_card  # noqa: E402

EXP = dict(description="test", step="answer", kind="sample", model="qwen3-32b", tag="t", papers="papers_9108.csv", n_samples=3,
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
    whole = pipeline.run_answer(_exp(tmp_path), tag="whole", model=tiny_model, tokenizer=tokenizer)
    real, calls = pipeline.generate_sampled, []

    def cut_at_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "generate_sampled", cut_at_the_second_batch)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_answer(_exp(tmp_path), tag="resumed", model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "generate_sampled", real)                  # not undo(): it would drop the data root too
    resumed = pipeline.run_answer(_exp(tmp_path), tag="resumed", model=tiny_model, tokenizer=tokenizer)

    card = read_run_card(whole)
    assert card["status"] == "complete" and card["written"] == card["expected"] == {"sample": 9}
    assert not (whole / GREEDY_FILE).exists()                                 # a sampled run writes no greedy answers
    rows = _rows(whole, SAMPLES_FILE)
    papers = [p["paper_id"] for p in load_papers(pipeline.path("data") / "inputs" / EXP["papers"])]
    assert [(r["paper_id"], r["sample_index"]) for r in rows] == [(p, j) for p in papers for j in range(3)]
    assert [r["batch_index"] for r in rows] == [0] * 4 + [1] * 4 + [2]
    first = {r["batch_index"]: r for r in reversed(rows)}                    # the first row of each batch
    assert [(first[b]["paper_id"], first[b]["sample_index"]) for b in (0, 1, 2)] == [(papers[0], 0), (papers[1], 1), (papers[2], 2)]
    assert all(r["batch_seed"] == batch_seed(42, first[r["batch_index"]]["paper_id"], first[r["batch_index"]]["sample_index"])
               for r in rows)
    triple = lambda run: [(r["paper_id"], r["sample_index"], r["text"]) for r in _rows(run, SAMPLES_FILE)]  # noqa: E731
    assert triple(resumed) == triple(whole)
    second = [r for r in rows if r["batch_index"] == 1]                      # batch 1 drawn again from its recorded seed
    prompts = {p: open_prompt(tokenizer, x["title"], x["year"]) for x in load_papers(pipeline.path("data") / "inputs" / EXP["papers"])
               for p in [x["paper_id"]]}
    again = generate_sampled(tiny_model, tokenizer, [prompts[r["paper_id"]] for r in second], seed=second[0]["batch_seed"],
                             max_new_tokens=EXP["max_new_tokens"], temperature=EXP["temperature"], top_p=None, top_k=None)
    assert [g.text for g in again] == [r["text"] for r in second]
    assert pipeline.run_answer(_exp(tmp_path), tag="whole", model=tiny_model, tokenizer=tokenizer) == whole   # complete: left as it is


@pytest.mark.parametrize("where", ["before the README", "after the README", "after COMPLETE"])
def test_a_stop_while_the_run_is_completed_loses_no_sampled_answer(where, tmp_path, tiny_model, tokenizer, monkeypatch):
    """Stopped before the README, after it (before status COMPLETE) and after COMPLETE (before the compression)."""
    real_card = pipeline.write_run_card

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    def stop_at_complete(run_dir, **fields):
        if fields.get("status") == "complete":
            raise KeyboardInterrupt
        return real_card(run_dir, **fields)

    target, fake = {"before the README": ("run_readme", stop), "after the README": ("write_run_card", stop_at_complete),
                    "after COMPLETE": ("compress_jsonl", stop)}[where]
    original = getattr(pipeline, target)
    monkeypatch.setattr(pipeline, target, fake)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_answer(_exp(tmp_path), tag=where.replace(' ', '-'), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, target, original)
    run = pipeline.run_answer(_exp(tmp_path), tag=where.replace(' ', '-'), model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["status"] == "complete" and len(_rows(run, SAMPLES_FILE)) == 9
    assert not (run / SAMPLES_FILE).exists()                                  # compressed in the end


def test_a_greedy_experiment_file_runs_greedy_answers_only(tmp_path, tiny_model, tokenizer):
    f = tmp_path / "greedy_test.yaml"
    f.write_text(json.dumps({k: v for k, v in EXP.items() if k in pipeline.KIND_KEYS["greedy"]} | {"kind": "greedy"}),
                 encoding="utf-8")
    run = pipeline.run_answer(f, tag="g", model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["written"] == {"greedy": 3} and len(_rows(run, GREEDY_FILE)) == 3
    assert not (run / SAMPLES_FILE).exists()

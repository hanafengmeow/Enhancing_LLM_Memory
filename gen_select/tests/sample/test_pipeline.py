"""pipeline.py: a run cut after one batch and resumed draws exactly what one uninterrupted run draws (the per-batch
seed rule); a resume after a stop in the middle of a batch keeps the complete batches, draws the cut one again and
writes no row twice, and refuses rows outside the plan; a stop while the run is completed loses nothing."""

import json

import pytest

pytest.importorskip("torch")

from gen_select.sample import pipeline  # noqa: E402
from gen_select.sample.results import GREEDY_FILE, SAMPLES_FILE  # noqa: E402
from gen_select.sample.sampling import batch_seed, generate_sampled  # noqa: E402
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
    assert card["status"] == "complete" and card["written"] == card["expected"] == {"greedy": 3, "samples": 9}
    rows = _rows(whole, SAMPLES_FILE)
    papers = [r["paper_id"] for r in _rows(whole, GREEDY_FILE)]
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
    assert pipeline.run_sample(_exp(tmp_path), tag="whole", model=tiny_model, tokenizer=tokenizer) == whole   # complete: left as it is


def test_a_resume_redraws_a_batch_cut_in_the_middle_and_writes_no_row_twice(tmp_path):
    batches = pipeline.plan_batches([({"paper_id": p}, j) for p in "xyz" for j in range(2)], 4)   # 4, 2 rows
    key = lambda it: (it[0]["paper_id"], it[1])  # noqa: E731
    calls = []

    def answer(b, batch):
        calls.append(b)
        return [{"paper_id": p["paper_id"], "sample_index": j, "batch_index": b, "text": f"draw {len(calls)}"}
                for p, j in batch]

    file = tmp_path / SAMPLES_FILE
    full, cut = answer(0, batches[0]), answer(1, batches[1])
    file.write_text("".join(json.dumps(r) + "\n" for r in full) + json.dumps(cut[0]) + "\n" + '{"paper_id": "z", "sam',
                    encoding="utf-8")                      # batch 0 complete, batch 1: one row and a torn line
    calls.clear()
    assert pipeline.append_batches(file, batches, key, answer, "test") == 1 and calls == [1]
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    assert sorted(key((r, r["sample_index"])) for r in rows) == sorted(key(it) for b in batches for it in b)
    assert [r["text"] for r in rows if r["batch_index"] == 1] == ["draw 1", "draw 1"]    # drawn again, whole
    file.write_text(file.read_text(encoding="utf-8") + json.dumps({**rows[0], "batch_index": 7}) + "\n", encoding="utf-8")
    with pytest.raises(pipeline.RunConfigError):                                      # a row outside the plan
        pipeline.append_batches(file, batches, key, answer, "test")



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
        pipeline.run_sample(_exp(tmp_path), tag=where.replace(' ', '-'), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, target, original)
    run = pipeline.run_sample(_exp(tmp_path), tag=where.replace(' ', '-'), model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["status"] == "complete" and len(_rows(run, SAMPLES_FILE)) == 9
    assert not (run / SAMPLES_FILE).exists()                                  # compressed in the end

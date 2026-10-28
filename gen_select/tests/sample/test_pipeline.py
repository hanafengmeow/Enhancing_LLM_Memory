"""pipeline.py: a run writes exactly the planned rows and a second run draws the same samples; a resume after a stop
in the middle of a batch keeps the complete batches, draws the cut one again and writes no row twice."""

import json

import pytest

pytest.importorskip("torch")

from gen_select.sample import pipeline  # noqa: E402
from gen_select.sample.results import GREEDY_FILE, SAMPLES_FILE  # noqa: E402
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


def test_a_run_writes_the_planned_rows_and_a_second_run_draws_the_same(tmp_path, tiny_model, tokenizer):
    a = pipeline.run_sample(_exp(tmp_path), tag="a", model=tiny_model, tokenizer=tokenizer)
    b = pipeline.run_sample(_exp(tmp_path), tag="b", model=tiny_model, tokenizer=tokenizer)
    card = read_run_card(a)
    assert card["status"] == "complete" and card["written"] == card["expected"] == {"greedy": 3, "samples": 9}
    samples = _rows(a, SAMPLES_FILE)
    assert sorted((r["paper_id"], r["sample_index"]) for r in samples) == sorted(
        (p, j) for p in {r["paper_id"] for r in _rows(a, GREEDY_FILE)} for j in range(3))
    assert [r["batch_index"] for r in samples] == [0] * 4 + [1] * 4 + [2]        # batches of 4 rows, paper order
    assert [r["text"] for r in samples] == [r["text"] for r in _rows(b, SAMPLES_FILE)]
    assert pipeline.run_sample(_exp(tmp_path), tag="a", model=tiny_model, tokenizer=tokenizer) == a   # complete: left as it is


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



def test_a_stop_while_the_run_is_completed_loses_no_sampled_answer(tmp_path, tiny_model, tokenizer, monkeypatch):
    def stop(card):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "run_readme", stop)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_sample(_exp(tmp_path), tag="stopped", model=tiny_model, tokenizer=tokenizer)
    monkeypatch.undo()
    run = pipeline.run_sample(_exp(tmp_path), tag="stopped", model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["status"] == "complete" and len(_rows(run, SAMPLES_FILE)) == 9

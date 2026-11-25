"""How an answer run is read back: the names, one run's rows, a set of shard runs read as one and every way they can
fail to fit, and the columns' documentation."""

import json
import re
import shutil
from pathlib import Path

import pytest

from shared_core.common.runs import UpstreamError, read_run_card, run_ref

from starts_choice.answer import results
from starts_choice.answer.results import (ANSWER_COLUMNS, CANDIDATE_COLUMNS, CHOICE_COLUMNS, load_run, load_shards,
                                          pool_label, run_readme, shard_runs, shard_tag, split_label)

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]


def _edit_card(run: Path, change) -> None:
    card = json.loads((run / "run.json").read_text())
    change(card)
    (run / "run.json").write_text(json.dumps(card))


def test_names():
    assert pool_label("starts", 8) == "starts@8" and split_label("ordinary@32") == ("ordinary", 32)
    assert shard_tag("test-v3", (2, 4)) == "test-v3-s2of4" and shard_tag("test-v3", None) == "test-v3"
    assert results.SELECTORS == ("count", "forward_sum", "forward_mean", "choice") and results.ARMS == ("ordinary", "starts")


def test_load_run_gives_the_rows_by_paper_and_pool(answered, copy_root):
    run = load_run(f"answer/{answered[1][0].name}")
    assert sorted(run["candidates"]) == ["p1", "p3", "p5"] and run["card"]["settings"]["shard"] == {"k": 1, "n": 2}
    assert {k: len(v) for k, v in run["candidates"]["p1"].items()} == {"ordinary@2": 2, "ordinary@4": 4, "starts@2": 2, "starts@4": 4}
    assert set(run["candidates"]["p1"]["starts@4"][0]) == {"text", "finish_reason", "prompt_tokens", "new_tokens", "overhead_tokens"}
    assert [a["answer"] for a in run["answers"]["p1"]["ordinary@4"]] == [0, 1, 2] and "greedy" in run["answers"]["p1"]
    assert set(run["answers"]["p1"]["ordinary@4"][0]) == {"answer", "text", "finish_reason", "count", "forward_sum", "forward_mean"}
    assert "ordinary@2" in run["choices"]["p5"] and "ordinary@2" not in run["choices"].get("p1", {})


def test_load_run_refuses_what_is_not_a_complete_answer_run(answered, copy_root):
    run = copy_root / "data" / "runs" / "answer" / answered[1][0].name
    with pytest.raises(UpstreamError, match="not a run of the answer step"):
        load_run("evaluate/x")
    with pytest.raises(UpstreamError, match="no complete answer run"):
        load_run("answer/2000-01-01_qwen3-32b_nothing")
    (run / "choices.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="has no choices.jsonl.gz here"):
        load_run(run_ref(run))
    _edit_card(run, lambda c: c.update(status="started"))
    with pytest.raises(UpstreamError, match="no complete answer run"):
        load_run(run_ref(run))


def test_the_two_shards_read_as_one(answered, copy_root):
    got = load_shards("t", 2, "qwen3-32b", IDS)
    assert got["runs"] == [f"answer/{r.name}" for r in answered[1]] and got["ignored"] == []
    assert sorted(got["candidates"]) == IDS and sorted(got["answers"]) == IDS
    assert got["settings"]["prefix_ks"] == [2, 4] and "shard" not in got["settings"] and "n_papers" not in got["settings"]
    assert got["settings"]["papers_sha256"] == read_run_card(answered[1][0])["settings"]["papers_sha256"]


def test_a_missing_incomplete_or_doubled_shard_is_refused(answered, copy_root):
    folder = copy_root / "data" / "runs" / "answer"
    one, two = (folder / r.name for r in answered[1])
    with pytest.raises(UpstreamError, match="shard 1 of 3 is missing: no run tagged t-s1of3"):
        load_shards("t", 3, "qwen3-32b", IDS)
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing"):
        load_shards("other", 2, "qwen3-32b", IDS)
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing"):
        load_shards("t", 2, "qwen3-8b", IDS)                                   # another model's runs are not these
    later = folder / two.name.replace(two.name.split("_")[0], "2031-01-01")
    shutil.copytree(two, later)
    with pytest.raises(UpstreamError, match="shard 2 of 2 is present twice"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(later, lambda c: c.update(status="started"))                    # a cut job's folder beside the complete run
    got = load_shards("t", 2, "qwen3-32b", IDS)
    assert got["ignored"] == [run_ref(later)] and got["runs"][1] == run_ref(two)
    _edit_card(two, lambda c: c.update(status="started"))
    with pytest.raises(UpstreamError, match="shard 2 of 2 is incomplete"):
        load_shards("t", 2, "qwen3-32b", IDS)
    shutil.rmtree(two)
    shutil.rmtree(later)
    with pytest.raises(UpstreamError, match="shard 2 of 2 is missing"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_shards_with_other_settings_or_another_input_are_refused(answered, copy_root):
    two = copy_root / "data" / "runs" / "answer" / answered[1][1].name
    _edit_card(two, lambda c: c["settings"].update(choice_orders=1))
    with pytest.raises(UpstreamError, match="differ in their settings: \\['choice_orders'\\]"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(two, lambda c: c["settings"].update(choice_orders=2, papers_sha256="0" * 64))
    with pytest.raises(UpstreamError, match="differ in their settings: \\['papers_sha256'\\]"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_every_paper_of_the_input_once(answered, copy_root):
    """Each shard must hold exactly its share of the input's papers (shard i: papers i-1, i-1+n, ...), so the union is
    every paper once: a shard holding another shard's papers, an input with one more paper and an input in another
    order are refused."""
    folder = copy_root / "data" / "runs" / "answer"
    one, two = (folder / r.name for r in answered[1])
    with pytest.raises(UpstreamError, match="holds 3 papers, not exactly the 4 of shard 1 of 2"):
        load_shards("t", 2, "qwen3-32b", [*IDS, "p7"])
    with pytest.raises(UpstreamError, match="not exactly the 3 of shard 1 of 2"):
        load_shards("t", 2, "qwen3-32b", ["p2", "p1", "p3", "p4", "p5", "p6"])
    shutil.rmtree(two)
    shutil.copytree(one, two)                                                  # shard 2's folder holding shard 1's papers
    _edit_card(two, lambda c: c["settings"].update(shard={"k": 2, "n": 2}))
    with pytest.raises(UpstreamError, match="not exactly the 3 of shard 2 of 2"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_a_paper_without_every_pool_is_refused(answered, copy_root, monkeypatch):
    real = results.load_run

    def short(ref):
        run = real(ref)
        run["candidates"]["p1"]["starts@4"].pop()
        return run

    monkeypatch.setattr(results, "load_run", short)
    with pytest.raises(UpstreamError, match="paper p1 does not have every pool at its size"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_the_unsharded_run_is_one_shard(inputs, answer_exp, tokenizer, tiny_model):
    from starts_choice.answer.pipeline import run_answer
    run = run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer)
    got = load_shards("t", 1, "qwen3-32b", IDS)
    assert got["runs"] == [run_ref(run)] and sorted(got["candidates"]) == IDS
    assert shard_runs("t", 1, "qwen3-32b") == ([run], [])


def test_every_column_is_in_the_readme_s_metrics_table(answered):
    """data.md: every column a step writes is explained in the Metrics table of its README; also in the run's README."""
    text = (FOLDER / "src" / "starts_choice" / "answer" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    documented = set(re.findall(r"`([a-z_]+)`", metrics))
    assert not (set(CANDIDATE_COLUMNS) | set(ANSWER_COLUMNS) | set(CHOICE_COLUMNS)) - documented
    from shared_core.common.files import iter_jsonl_resume
    run = answered[1][1]
    for name, columns in (("candidates", CANDIDATE_COLUMNS), ("answers", ANSWER_COLUMNS), ("choices", CHOICE_COLUMNS)):
        written = set().union(*(set(r) for r in iter_jsonl_resume(run / f"{name}.jsonl")))
        assert written and written <= set(columns), name
    readme = (run / "README.md").read_text()
    assert readme == run_readme(read_run_card(run)) and "| forward_sum |" in readme and "shard: {'k': 2, 'n': 2}" in readme

"""Reading a greedy run back: one run, the shards of a tag as one, and every refusal (an incomplete run, a run of
another step, a row without a column, a paper twice, a count other than run.json's, shards that do not fit)."""

import gzip
import json

import pytest

from shared_core.common.answer_runs.rows import RowSchemaError
from shared_core.common.runs import UpstreamError, read_run_card

from starts_choice.greedy.results import GREEDY_COLUMNS, GREEDY_FILE, load_run, load_shards, run_readme

pytest.importorskip("torch")

IDS = [f"p{i}" for i in range(1, 7)]


def _rewrite(run, change):
    gz = run / (GREEDY_FILE + ".gz")
    rows = [json.loads(line) for line in gzip.open(gz, "rt", encoding="utf-8")]
    rows = change(rows)
    gz.unlink()
    (run / GREEDY_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_run_reads_one_row_per_paper(greedy_root):
    _, whole, _ = greedy_root
    got = load_run(whole)
    assert list(got["rows"]) == IDS and got["card"]["status"] == "complete"
    assert set(got["rows"]["p1"]) == set(GREEDY_COLUMNS)
    assert set(load_run(whole, columns=("text",))["rows"]["p1"]) == {"text"}


def test_load_shards_reads_the_shards_as_one_run(greedy_root):
    _, whole, _ = greedy_root
    got = load_shards("g", 2, "qwen3-32b", IDS)
    assert sorted(got["rows"]) == IDS and len(got["runs"]) == 2
    assert {p: r["token_ids"] for p, r in got["rows"].items()} == {p: r["token_ids"] for p, r in load_run(whole)["rows"].items()}
    with pytest.raises(UpstreamError, match="not exactly"):
        load_shards("g", 2, "qwen3-32b", IDS[:5])


def test_an_incomplete_run_or_another_step_s_run_is_refused(greedy_root):
    _, whole, _ = greedy_root
    card = read_run_card(whole)
    (whole / "run.json").write_text(json.dumps({**card, "status": "started"}), encoding="utf-8")
    with pytest.raises(UpstreamError, match="no complete greedy run"):
        load_run(whole)
    with pytest.raises(UpstreamError, match="not a run of the greedy step"):
        load_run("answer/whatever")


def test_a_row_without_a_column_is_refused(greedy_root):
    _, whole, _ = greedy_root
    _rewrite(whole, lambda rows: [{k: v for k, v in r.items() if k != "logp_sum"} for r in rows])
    with pytest.raises(RowSchemaError, match="logp_sum"):
        load_run(whole)


def test_a_paper_twice_or_a_count_other_than_run_json_s_is_refused(greedy_root):
    _, whole, shards = greedy_root
    _rewrite(whole, lambda rows: rows + [rows[0]])
    with pytest.raises(UpstreamError, match="twice"):
        load_run(whole)
    _rewrite(shards[0], lambda rows: rows[:-1])
    with pytest.raises(UpstreamError, match="run.json recorded"):
        load_run(shards[0])


def test_a_missing_file_is_refused(greedy_root):
    _, whole, _ = greedy_root
    (whole / (GREEDY_FILE + ".gz")).unlink()
    with pytest.raises(UpstreamError, match="fetch"):
        load_run(whole)


def test_the_readme_lists_every_column(greedy_root):
    _, whole, _ = greedy_root
    text = run_readme(read_run_card(whole))
    assert all(f"| {k} |" in text for k in GREEDY_COLUMNS)

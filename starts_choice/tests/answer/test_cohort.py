"""The input rows without a model: the stored samples as generated, the gold part kept apart, the reader's and the
builder's refusals."""

import gzip
import json

import pytest

from shared_core.common.files import read_jsonl, sha256_file
from shared_core.common.runs import RunConfigError

from starts_choice.answer.cohort import (INPUT_FIELDS, authors_of, build_inputs, build_row, method_view, read_papers,
                                         stored_samples)


def _samples(pid="p", n=4):
    texts = [("Ann Smith; Bo Jones", "stop", 7), ("C. Brown", "stop", 4), ("A. Smith; B. Jo", "length", 96), ("", "stop", 0)]
    return [{"paper_id": pid, "sample_index": i, "text": t, "finish_reason": f, "n_tokens": k, "extra": 1}
            for i, (t, f, k) in enumerate(texts[:n])]


def _pair(pid="p", part="test", group="known", **change):
    return {"paper_id": pid, "title": "T", "year": 2000, "field": "f", "citation_bin": "0-2", "block_id": 1, "group": group,
            "part": part, "x_text": "Q", "y_minus": "C. Brown", "finish_reason": "stop", "authors": "['Ann Smith', 'Bo Jones']",
            "y_plus_rewritten": "", "y_minus_rewritten": "", **change}


def test_stored_samples_are_kept_as_generated_in_sample_order():
    rows = list(reversed(_samples()))
    assert [s["sample_index"] for s in stored_samples("p", rows, 4)] == [0, 1, 2, 3]
    assert stored_samples("p", rows, 3)[2] == {"sample_index": 2, "text": "A. Smith; B. Jo", "finish_reason": "length", "n_tokens": 96}
    with pytest.raises(ValueError, match="p: 5 samples asked, 4 stored"):
        stored_samples("p", rows, 5)
    with pytest.raises(ValueError, match="p: 1 samples asked, 0 stored"):
        stored_samples("p", [], 1)                            # a paper without any stored sample
    with pytest.raises(ValueError, match="not 0 .. k-1"):
        stored_samples("p", rows[:-1], 2)                     # sample 0 missing: a gap in the indices
    with pytest.raises(ValueError, match="not 0 .. k-1"):
        stored_samples("p", rows + rows[:1], 2)               # a sample twice


def test_a_row_keeps_the_gold_part_apart_and_the_view_drops_it():
    row = build_row(_pair(), _samples(), 2)
    assert tuple(row) == INPUT_FIELDS
    assert row["gold"] == {"authors": ["Ann Smith", "Bo Jones"]} and authors_of({"authors": ["X Y"]}) == ["X Y"]
    assert (row["question"], row["greedy_text"], row["greedy_finish"], row["group"], row["part"]) == ("Q", "C. Brown", "stop", "known", "test")
    assert [s["text"] for s in row["ordinary_samples"]] == ["Ann Smith; Bo Jones", "C. Brown"]
    view = method_view(row)
    assert "gold" not in view and set(view) == set(INPUT_FIELDS) - {"gold"}


def test_read_papers_refuses_rows_that_do_not_fit(tmp_path, input_rows, write_rows):
    rows = input_rows("test")
    f = write_rows(tmp_path / "ok.jsonl", rows)
    assert [r["paper_id"] for r in read_papers(f, "test")] == ["p1", "p2", "p3", "p4", "p5", "p6"]       # file order
    with pytest.raises(RunConfigError, match="is of part 'test'"):
        read_papers(f, "tune")
    with pytest.raises(RunConfigError, match="two rows"):
        read_papers(write_rows(tmp_path / "twice.jsonl", rows + rows[:1]), "test")
    with pytest.raises(RunConfigError, match="lacks \\['gold'\\]"):
        read_papers(write_rows(tmp_path / "nogold.jsonl", [{k: v for k, v in rows[0].items() if k != "gold"}]), "test")
    with pytest.raises(RunConfigError, match="no true author"):
        read_papers(write_rows(tmp_path / "empty_gold.jsonl", [{**rows[0], "gold": {"authors": []}}]), "test")
    with pytest.raises(RunConfigError, match="no papers"):
        read_papers(write_rows(tmp_path / "empty.jsonl", []), "test")


def _files(tmp_path, pairs, samples):
    pf, sf = tmp_path / "pairs.jsonl", tmp_path / "samples.jsonl.gz"
    pf.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    with gzip.open(sf, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(s) + "\n" for s in samples)
    return pf, sf


def test_build_inputs_keeps_every_paper_of_the_part_in_the_pairs_order(tmp_path):
    """No 'usable pair' filter and no group or bin filter: the recalled paper, the unknown paper and the paper whose
    rewritten sides are empty are all kept."""
    pairs = [_pair("b", group="unknown"), _pair("a", group="known", citation_bin="4097+"), _pair("c", group="recalled")]
    samples = _samples("a") + _samples("c") + _samples("b") + _samples("zz")       # zz: not a paper of the pairs file
    pf, sf = _files(tmp_path, pairs, samples)
    out = tmp_path / "inputs" / "papers.jsonl"
    built = build_inputs(pf, sf, "test", out, 3)
    rows = read_jsonl(out)
    assert [r["paper_id"] for r in rows] == ["b", "a", "c"] and built["papers"] == 3
    assert built["groups"] == {"known": 1, "recalled": 1, "unknown": 1}
    assert all(len(r["ordinary_samples"]) == 3 and "extra" not in r["ordinary_samples"][0] for r in rows)
    assert read_papers(out, "test") == rows
    file, source, sha = next(iter(__import__("csv").reader([built["manifest_line"]])))
    assert file == "papers.jsonl" and sha == sha256_file(out)
    assert sha256_file(pf) in source and sha256_file(sf) in source and "build_inputs.py" in source and "part test" in source


@pytest.mark.parametrize("pairs, samples, message", [
    ([_pair("a"), _pair("b", part="tune")], _samples("a") + _samples("b"), "b is a tune paper"),
    ([_pair("a")], _samples("a", 2), "a: 3 samples asked, 2 stored"),
    ([_pair("a")], [s for s in _samples("a") if s["sample_index"] != 1], "a: sample indices are not 0 .. k-1"),
    ([_pair("a"), _pair("b")], _samples("a"), "b: 3 samples asked, 0 stored"),
    ([_pair("a"), _pair("a")], _samples("a"), "two rows"),
    ([{k: v for k, v in _pair("a").items() if k != "block_id"}], _samples("a"), "lacks \\['block_id'\\]")])
def test_build_inputs_refuses(tmp_path, pairs, samples, message):
    pf, sf = _files(tmp_path, pairs, samples)
    with pytest.raises(ValueError, match=message):
        build_inputs(pf, sf, "test", tmp_path / "out.jsonl", 3)
    assert not (tmp_path / "out.jsonl").exists()                # a refusal writes nothing

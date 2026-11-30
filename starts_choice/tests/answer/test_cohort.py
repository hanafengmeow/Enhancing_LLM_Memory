"""The input rows without a model: the stored samples as generated, the gold part kept apart, one file or several read
in order, an input without stored samples (for the starts pool only), and the reader's and the builder's refusals."""

import gzip
import json

import pytest

from shared_core.common.files import read_jsonl, sha256_file
from shared_core.common.runs import RunConfigError

from starts_choice.answer.cohort import (INPUT_FIELDS, authors_of, build_inputs, build_row, method_view, read_all,
                                         read_papers, stored_samples)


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
    assert stored_samples("p", rows, 3)[2] == {"sample_index": 2, "text": "A. Smith; B. Jo", "finish_reason": "length",
                                               "n_tokens": 96}
    with pytest.raises(ValueError, match="p: 5 samples asked, 4 stored"):
        stored_samples("p", rows, 5)
    with pytest.raises(ValueError, match="p: 1 samples asked, 0 stored"):
        stored_samples("p", [], 1)                            # a paper without any stored sample
    with pytest.raises(ValueError, match="not 0 .. k-1"):
        stored_samples("p", rows[:-1], 2)                     # sample 0 missing: a gap in the indices
    with pytest.raises(ValueError, match="not 0 .. k-1"):
        stored_samples("p", rows + rows[:1], 2)               # a sample twice
    assert stored_samples("p", [], 0) == [] and stored_samples("p", rows, 0) == []      # none asked: none in the view


def test_a_row_keeps_the_gold_part_apart_and_the_view_drops_it():
    row = build_row(_pair(), _samples(), 2)
    assert tuple(row) == INPUT_FIELDS
    assert row["gold"] == {"authors": ["Ann Smith", "Bo Jones"]} and authors_of({"authors": ["X Y"]}) == ["X Y"]
    assert (row["question"], row["greedy_text"], row["greedy_finish"]) == ("Q", "C. Brown", "stop")
    assert (row["group"], row["part"]) == ("known", "test")
    assert [s["text"] for s in row["ordinary_samples"]] == ["Ann Smith; Bo Jones", "C. Brown"]
    view = method_view(row)
    assert "gold" not in view and set(view) == set(INPUT_FIELDS) - {"gold"}
    assert build_row(_pair(), [], 0)["ordinary_samples"] == []                # an input for the starts pool only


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
    with pytest.raises(RunConfigError, match="no papers"):
        read_papers(write_rows(tmp_path / "empty.jsonl", []))


def test_read_papers_without_a_part_accepts_any_part(tmp_path, input_rows, write_rows):
    """The answer step reads the files its experiment names whatever their part (a build file for the starts pool, a
    tune file); only a reader that names a part refuses the others. Every other refusal stays."""
    mixed = input_rows("tune")[:2] + input_rows("build")[2:4] + input_rows("test")[4:]
    f = write_rows(tmp_path / "mixed.jsonl", mixed)
    assert read_papers(f) == read_papers(f, None) == mixed
    assert [r["part"] for r in read_papers(f)] == ["tune", "tune", "build", "build", "test", "test"]
    with pytest.raises(RunConfigError, match="paper p3 is of part 'build'; this run is on the 'tune' part"):
        read_papers(f, "tune")
    with pytest.raises(RunConfigError, match="two rows"):
        read_papers(write_rows(tmp_path / "twice.jsonl", mixed + mixed[:1]))
    with pytest.raises(RunConfigError, match="no true author"):
        read_papers(write_rows(tmp_path / "empty_gold.jsonl", [{**mixed[0], "gold": {}}]))
    no_samples = [{**r, "ordinary_samples": []} for r in mixed]                # built with n_ordinary 0: still an input
    assert read_papers(write_rows(tmp_path / "starts_only.jsonl", no_samples)) == no_samples


def test_read_all_joins_the_files_in_the_order_given(tmp_path, input_rows, write_rows):
    """Papers p1-p3 in one file (tune) and p4-p6 in another (build): the rows of the first file named, then the
    second's, each in its file's order; the shards of a run are cut from this order."""
    rows = input_rows("tune")[:3], input_rows("build")[3:]
    one, two = write_rows(tmp_path / "one.jsonl", rows[0]), write_rows(tmp_path / "two.jsonl", rows[1])
    assert [r["paper_id"] for r in read_all([one, two])] == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert [r["paper_id"] for r in read_all([two, one])] == ["p4", "p5", "p6", "p1", "p2", "p3"]
    assert read_all([one]) == read_papers(one) and read_all([two, one]) == rows[1] + rows[0]


def test_read_all_refuses_a_paper_in_two_files_and_a_file_that_does_not_fit(tmp_path, input_rows, write_rows):
    one = write_rows(tmp_path / "one.jsonl", input_rows("tune")[:3])
    overlap = write_rows(tmp_path / "overlap.jsonl", input_rows("test")[2:])       # p3 again, as a test paper
    with pytest.raises(RunConfigError, match="paper p3 is in .*one.jsonl and in .*overlap.jsonl"):
        read_all([one, overlap])
    with pytest.raises(RunConfigError, match="paper p1 is in .*one.jsonl and in .*one.jsonl"):
        read_all([one, one])                                                    # the same file named twice
    with pytest.raises(RunConfigError, match="no input files"):
        read_all([])
    with pytest.raises(RunConfigError, match="empty.jsonl: no papers"):
        read_all([one, write_rows(tmp_path / "empty.jsonl", [])])
    with pytest.raises(RunConfigError, match="two rows"):
        read_all([write_rows(tmp_path / "twice.jsonl", input_rows()[:2] + input_rows()[:1])])


def _files(tmp_path, pairs, samples):
    """The pairs file and the samples extract; ``samples`` None: no samples file (the second path is None)."""
    pf, sf = tmp_path / "pairs.jsonl", tmp_path / "samples.jsonl.gz"
    pf.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    if samples is None:
        return pf, None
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
    assert "the first 3 stored samples in the view" in source


def test_build_inputs_without_stored_samples_is_an_input_for_the_starts_pool(tmp_path):
    """n_ordinary 0 and no samples file: every paper of the pairs file with an empty ``ordinary_samples``, a file the
    reader accepts; the manifest line says that no stored samples went in."""
    pairs = [_pair("b", part="build", group="unknown"), _pair("a", part="build")]
    pf, _ = _files(tmp_path, pairs, None)
    out = tmp_path / "inputs" / "papers_build.jsonl"
    built = build_inputs(pf, None, "build", out, 0)
    rows = read_jsonl(out)
    assert [(r["paper_id"], r["ordinary_samples"]) for r in rows] == [("b", []), ("a", [])] and built["papers"] == 2
    assert tuple(rows[0]) == INPUT_FIELDS and rows[0]["gold"] == {"authors": ["Ann Smith", "Bo Jones"]}
    assert read_papers(out, "build") == rows and built["groups"] == {"known": 1, "unknown": 1}
    file, source, sha = next(iter(__import__("csv").reader([built["manifest_line"]])))
    assert (file, sha) == ("papers_build.jsonl", sha256_file(out))
    assert sha256_file(pf) in source and "and no stored samples; part build, every paper" in source


def test_build_inputs_refuses_samples_that_do_not_fit_n_ordinary(tmp_path):
    """0 takes no samples file and more needs one: a file given with 0 would be silently left out, and a count without
    a file would have nothing to take."""
    pf, sf = _files(tmp_path, [_pair("a")], _samples("a"))
    with pytest.raises(ValueError, match="n_ordinary 0 with a samples file: 0 takes none, more needs one"):
        build_inputs(pf, sf, "test", tmp_path / "out.jsonl", 0)
    with pytest.raises(ValueError, match="n_ordinary 3 with no samples file: 0 takes none, more needs one"):
        build_inputs(pf, None, "test", tmp_path / "out.jsonl", 3)
    assert not (tmp_path / "out.jsonl").exists()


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

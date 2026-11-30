"""scripts/answer/build_inputs.py as a command: the file it writes under data/inputs/, the manifest line it prints, the
input without stored samples (--n-ordinary 0, no --samples) and its refusals."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from shared_core.common.files import read_jsonl, sha256_file

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def _script():
    spec = importlib.util.spec_from_file_location("starts_choice_build_inputs", FOLDER / "scripts" / "answer" / "build_inputs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sources(tmp_path, parts=("test", "test"), n_samples=(32, 32), skip=None, samples=True):
    """The command's source arguments: a pairs file of papers p0, p1, ... and, with ``samples``, their stored samples."""
    pairs = [{"paper_id": f"p{i}", "title": f"T{i}", "year": 2000 + i, "field": "f", "citation_bin": "0-2", "block_id": i,
              "group": "known", "part": part, "x_text": f"Q{i}", "y_minus": "C. Brown", "finish_reason": "stop",
              "authors": ["Ann Smith"]} for i, part in enumerate(parts)]
    stored = [{"paper_id": f"p{i}", "sample_index": j, "text": f"s{j}", "finish_reason": "stop", "n_tokens": 3}
              for i, n in enumerate(n_samples) for j in range(n) if (i, j) != skip]
    pf, sf = tmp_path / "pairs.jsonl", tmp_path / "samples.jsonl.gz"
    pf.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    if not samples:
        return ["--pairs", str(pf)]
    with gzip.open(sf, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(s) + "\n" for s in stored)
    return ["--pairs", str(pf), "--samples", str(sf)]


def test_it_writes_the_input_file_and_prints_its_manifest_line(tmp_path, data_root, capsys):
    args = _sources(tmp_path, n_samples=(32, 40))
    _script().main([*args, "--part", "test", "--out", "papers_x.jsonl", "--n-ordinary", "32"])
    out = data_root / "data" / "inputs" / "papers_x.jsonl"
    rows = read_jsonl(out)
    assert [r["paper_id"] for r in rows] == ["p0", "p1"]
    assert [len(r["ordinary_samples"]) for r in rows] == [32, 32]             # the first 32 asked, also of 40 stored
    assert [s["sample_index"] for s in rows[1]["ordinary_samples"]] == list(range(32))
    counts, line = capsys.readouterr().out.strip().splitlines()
    assert json.loads(counts) == {"papers": 2, "groups": {"known": 2}}
    assert line.startswith('papers_x.jsonl,"built by starts_choice/scripts/answer/build_inputs.py from ')
    assert line.endswith(f",{sha256_file(out)}") and "the first 32 stored samples" in line


@pytest.mark.parametrize("kwargs, message", [
    (dict(parts=("test", "tune")), "p1 is a tune paper"),
    (dict(n_samples=(32, 31)), "p1: 32 samples asked, 31 stored"),
    (dict(n_samples=(32, 33), skip=(1, 4)), "p1: sample indices are not 0 .. k-1")])
def test_it_refuses(tmp_path, data_root, kwargs, message):
    with pytest.raises(SystemExit, match=message):
        _script().main([*_sources(tmp_path, **kwargs), "--part", "test", "--out", "papers_x.jsonl", "--n-ordinary", "32"])
    assert not (data_root / "data" / "inputs" / "papers_x.jsonl").exists()


def test_the_number_of_samples_must_be_given(tmp_path, data_root, capsys):
    """No default in code: the samples per paper are the answer experiment's n_ordinary, named on the command line."""
    with pytest.raises(SystemExit):
        _script().main([*_sources(tmp_path), "--part", "test", "--out", "papers_x.jsonl"])
    assert "--n-ordinary" in capsys.readouterr().err and not (data_root / "data" / "inputs" / "papers_x.jsonl").exists()


def test_n_ordinary_can_be_set(tmp_path, data_root):
    _script().main([*_sources(tmp_path, n_samples=(8, 8)), "--part", "test", "--out", "papers_8.jsonl", "--n-ordinary", "8"])
    assert [len(r["ordinary_samples"]) for r in read_jsonl(data_root / "data" / "inputs" / "papers_8.jsonl")] == [8, 8]


def test_without_stored_samples_it_writes_an_input_for_the_starts_pool(tmp_path, data_root, capsys):
    """The build part has no stored samples: --n-ordinary 0 and no --samples give every paper of the pairs file with an
    empty ``ordinary_samples``, and the manifest line says so."""
    args = _sources(tmp_path, parts=("build", "build", "build"), samples=False)
    built = _script().main([*args, "--part", "build", "--out", "papers_build.jsonl", "--n-ordinary", "0"])
    out = data_root / "data" / "inputs" / "papers_build.jsonl"
    rows = read_jsonl(out)
    assert [(r["paper_id"], r["part"], r["ordinary_samples"]) for r in rows] == [(f"p{i}", "build", []) for i in range(3)]
    assert all(r["gold"] == {"authors": ["Ann Smith"]} and r["question"] == f"Q{i}" for i, r in enumerate(rows))
    counts, line = capsys.readouterr().out.strip().splitlines()
    assert json.loads(counts) == {"papers": 3, "groups": {"known": 3}} and built["papers"] == 3
    assert line == built["manifest_line"] and line.endswith(f",{sha256_file(out)}")
    assert "and no stored samples; part build, every paper" in line and "stored samples in the view" not in line


@pytest.mark.parametrize("samples, n, message", [
    (True, "0", "n_ordinary 0 with a samples file: 0 takes none, more needs one"),
    (False, "32", "n_ordinary 32 with no samples file: 0 takes none, more needs one")])
def test_the_samples_file_and_n_ordinary_must_agree(tmp_path, data_root, samples, n, message):
    """--samples with --n-ordinary 0 (the file would be left out without a word) and a count without --samples are
    refused before anything is written."""
    with pytest.raises(SystemExit, match=message):
        _script().main([*_sources(tmp_path, samples=samples), "--part", "test", "--out", "papers_x.jsonl", "--n-ordinary", n])
    assert not (data_root / "data" / "inputs" / "papers_x.jsonl").exists()

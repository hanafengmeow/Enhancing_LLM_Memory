"""The vector files, the manifest and the loaders of a vectors run (elm.stages.vectors.results)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import results  # noqa: E402

SRC = Path(__file__).resolve().parents[3] / "src"


def test_vectors_are_stored_at_unit_length_with_their_natural_norm(tmp_path):
    v = torch.randn(2, 4) * 3
    f = results.save_vector(tmp_path, v, v.norm(dim=-1), "c1", results.REAL, "mean", 0, 7, tau=0.5)
    assert f.name == "vectors_mean.pt"
    d = results.load_vector(f)
    assert torch.allclose(d["vector"].norm(dim=-1), torch.ones(2), atol=1e-5) and torch.allclose(d["natural_norm"], v.norm(dim=-1))
    assert torch.allclose(d["vector"] * d["natural_norm"][:, None], v, atol=1e-5)
    assert (d["method"], d["kind"], d["aggregation"], d["seed"], d["n_papers"], d["tau"]) == ("c1", "real", "mean", 0, 7, 0.5)
    results.save_vector(tmp_path, v, v.norm(dim=-1), "c1", results.SHUFFLED, "mean", 3, 7)
    assert [x["file"] for x in results.load_vectors(tmp_path)] == ["vectors_mean.pt", "vectors_shuffled3.pt"]
    assert [x["seed"] for x in results.load_vectors(tmp_path, kind=results.SHUFFLED)] == [3]
    assert results.vector_name(results.SHUFFLED, seed=2) == "shuffled2" and results.vector_name(results.REAL, "pca") == "pca"
    assert not list(tmp_path.glob(".*.tmp"))                                                  # saved through a rename
    assert [f.name for f in results.vector_files(tmp_path, ["mean", "pca"], range(1, 3))] == [
        "vectors_mean.pt", "vectors_pca.pt", "vectors_shuffled1.pt", "vectors_shuffled2.pt"]
    with pytest.raises(ValueError):
        results.vector_name("other")
    with pytest.raises(ValueError):
        results.vector_name(results.REAL)


def test_manifest_and_norm_loaders(tmp_path):
    rows = results.manifest_rows("vectors_mean.pt", "c1", results.REAL, "mean", 0, 5, torch.tensor([2.0, 4.0]), ["known", "notsure"],
                                 "group_tight", ["0-2", "3-4"])
    assert rows[1] == {"file": "vectors_mean.pt", "method": "c1", "aggregation": "mean", "kind": "real", "seed": 0, "n_papers": 5,
                       "groups": "known+notsure", "group_column": "group_tight", "bins": "0-2,3-4", "layer": 1, "natural_norm": 4.0}
    assert tuple(rows[1]) == results.MANIFEST_COLUMNS
    assert results.bins_label(None) == results.bins_label("all") == "all" and results.bins_label(["4097+"]) == "4097+"
    pd.DataFrame(rows, columns=list(results.MANIFEST_COLUMNS)).to_csv(tmp_path / results.MANIFEST_FILE, index=False)
    assert results.natural_norms(tmp_path, "mean") == {0: 2.0, 1: 4.0}
    with pytest.raises(KeyError):
        results.natural_norms(tmp_path, "pca")
    pd.DataFrame({"layer": [0, 1], "typical_norm": [10.0, 20.0], "last_prompt": [9.0, 19.0], "generated": [11.0, 21.0],
                  "n_papers": [2, 2], "n_positions": [8, 8]}).to_csv(tmp_path / results.TYPICAL_NORM_FILE, index=False)
    assert results.typical_norms(tmp_path) == {0: 10.0, 1: 20.0}
    assert results.relative_norms(tmp_path, "mean") == {0: 0.2, 1: 0.2} and results.run_methods(tmp_path) == {"c1"}   # steer's unit (2026-10-27)
    assert results.load_states(tmp_path) == {}
    assert set(results.WRITTEN_COLUMNS) == {results.MANIFEST_FILE, results.TYPICAL_NORM_FILE, results.CHECKS_FILE,
                                            results.BUILD_FALSE_LISTS_FILE}
    assert not hasattr(results, "load_checks") and not hasattr(results, "run_method")       # unused, removed (audit DUP-M2)


def test_build_false_lists_and_the_papers_of_the_build_texts(tmp_path):
    """load_build_text_papers: every paper whose author list is written in a build text (the evaluate stage's
    no_leak variant): the build papers with at least one false list and every source, the dev pool's tune
    papers included; a build paper without a list writes no text."""
    assert results.load_build_false_lists(tmp_path) == {} and results.load_build_text_papers(tmp_path) == set()
    recs = [dict(zip(results.BUILD_LIST_KEYS, ("p1", [["A. One"], ["B. Two"]], ["p2", "t9"], 1, 0, 0, "dev"))),
            dict(zip(results.BUILD_LIST_KEYS, ("p2", [["C. Three"]], ["p1"], 0, 0, 0, None))),
            dict(zip(results.BUILD_LIST_KEYS, ("p3", [], [], None, 0, 0, None)))]
    (tmp_path / results.BUILD_FALSE_LISTS_FILE).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert results.load_build_false_lists(tmp_path) == {r["paper_id"]: r for r in recs}
    assert results.load_build_text_papers(tmp_path) == {"p1", "p2", "t9"}


def test_the_tables_load_without_torch():
    """Audit STR-S11: the evaluate stage runs on a laptop without torch and reads this module's tables, so the
    module imports torch only inside the functions that read or write a tensor file."""
    code = "import sys; sys.modules['torch'] = None; import elm.stages.vectors.results as r; print(r.REAL)"
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "real", out.stderr

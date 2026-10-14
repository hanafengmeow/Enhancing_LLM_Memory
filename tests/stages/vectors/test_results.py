"""The vector files, the manifest and the loaders of a vectors run (elm.stages.vectors.results)."""

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import results  # noqa: E402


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
    with pytest.raises(ValueError):
        results.vector_name("other")
    with pytest.raises(ValueError):
        results.vector_name(results.REAL)


def test_manifest_and_norm_loaders(tmp_path):
    rows = results.manifest_rows("vectors_mean.pt", "c1", results.REAL, "mean", 0, 5, torch.tensor([2.0, 4.0]))
    assert rows[1] == {"file": "vectors_mean.pt", "method": "c1", "aggregation": "mean", "kind": "real", "seed": 0, "n_papers": 5,
                       "layer": 1, "natural_norm": 4.0}
    pd.DataFrame(rows, columns=list(results.MANIFEST_COLUMNS)).to_csv(tmp_path / results.MANIFEST_FILE, index=False)
    assert results.run_method(tmp_path) == "c1" and results.natural_norms(tmp_path, "mean") == {0: 2.0, 1: 4.0}
    with pytest.raises(KeyError):
        results.natural_norms(tmp_path, "pca")
    pd.DataFrame({"layer": [0, 1], "typical_norm": [10.0, 20.0], "last_prompt": [9.0, 19.0], "generated": [11.0, 21.0],
                  "n_papers": [2, 2], "n_positions": [8, 8]}).to_csv(tmp_path / results.TYPICAL_NORM_FILE, index=False)
    assert results.typical_norms(tmp_path) == {0: 10.0, 1: 20.0}
    assert results.load_states(tmp_path) == {}
    assert set(results.WRITTEN_COLUMNS) == {results.MANIFEST_FILE, results.TYPICAL_NORM_FILE, results.CHECKS_FILE,
                                            results.BUILD_FALSE_LISTS_FILE}


def test_build_false_lists_loader(tmp_path):
    assert results.load_build_false_lists(tmp_path) == {}
    rec = dict(zip(results.BUILD_LIST_KEYS, ("p1", [["A. One", "B. Two"]], ["p2"], 1, 0, 0)))
    (tmp_path / results.BUILD_FALSE_LISTS_FILE).write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert results.load_build_false_lists(tmp_path) == {"p1": rec}

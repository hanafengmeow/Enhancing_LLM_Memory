"""The CPU part of a vectors run (elm.stages.vectors.assemble): when the stored vectors are kept and when they
are rebuilt; the pipeline tests run the whole part end to end (test_pipeline.py)."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import assemble  # noqa: E402
from elm.stages.vectors.report import write_manifest  # noqa: E402
from elm.stages.vectors.results import REAL, SHUFFLED, manifest_rows, save_vector  # noqa: E402

VCFG = {"aggregations": ["mean", "wmean"], "wmean_taus": [0.5, 1, 2], "wmean_min_share": 0.5, "n_shuffled": 1}


def _diffs(n=6):
    g = torch.Generator().manual_seed(1)
    return {"paper_ids": [f"p{i}" for i in range(n)], "diff": torch.randn(n, 2, 4, generator=g).to(torch.bfloat16)}


def test_stored_vectors_are_kept_only_when_complete_and_from_the_same_papers(tmp_path):
    diffs = _diffs()
    assert assemble.stored_vectors(tmp_path, "c1", VCFG["aggregations"], [1], 6) is None             # nothing yet
    vectors, manifest, info = assemble.build_vectors(tmp_path, diffs, "c1", [-1.0] * 6, VCFG, ["known"], "group", None)
    assert [v["file"] for v in vectors] == ["vectors_mean.pt", "vectors_shuffled1.pt", "vectors_wmean.pt"]
    assert set(info) == {"tau", "n_eff", "n_missing"} and len(manifest) == 3 * 2
    kept = assemble.stored_vectors(tmp_path, "c1", VCFG["aggregations"], [1], 6)
    assert kept is not None and [v["file"] for v in kept[0]] == [v["file"] for v in vectors] and kept[2] == info
    assert list(kept[1]["file"]) == list(manifest["file"]) and list(kept[1].columns) == list(manifest.columns)
    assert assemble.stored_vectors(tmp_path, "c1", VCFG["aggregations"], [1], 7) is None             # more papers since
    assert assemble.stored_vectors(tmp_path, "c2", VCFG["aggregations"], [1], 6) is None             # another method
    assert assemble.stored_vectors(tmp_path, "c1", VCFG["aggregations"], [1, 2], 6) is None          # a shuffled file missing
    (tmp_path / "vectors_wmean.pt").unlink()
    assert assemble.stored_vectors(tmp_path, "c1", VCFG["aggregations"], [1], 6) is None             # a killed run: rebuilt
    again, _, _ = assemble.vectors_of(tmp_path, diffs, "c1", [-1.0] * 6, VCFG, ["known"], "group", None)
    assert [v["file"] for v in again] == [v["file"] for v in vectors] and torch.equal(again[0]["vector"], vectors[0]["vector"])


def test_an_extra_vector_file_in_the_folder_rebuilds_them(tmp_path):
    diffs = _diffs()
    assemble.build_vectors(tmp_path, diffs, "c1", None, VCFG, ["known"], "group", None)
    v = torch.ones(2, 4)
    f = save_vector(tmp_path, v, v.norm(dim=-1), "c1", REAL, "pca", 0, 6)
    write_manifest(tmp_path, manifest_rows(f.name, "c1", REAL, "pca", 0, 6, v.norm(dim=-1), ["known"], "group", None)
                   + manifest_rows("vectors_shuffled1.pt", "c1", SHUFFLED, "mean", 1, 6, v.norm(dim=-1), ["known"], "group", None))
    assert assemble.stored_vectors(tmp_path, "c1", VCFG["aggregations"], [1], 6) is None

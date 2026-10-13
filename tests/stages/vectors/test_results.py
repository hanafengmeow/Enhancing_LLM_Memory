"""The vector files and their loaders (elm.stages.vectors.results)."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import results  # noqa: E402


def test_save_and_load_vectors(tmp_path):
    v = torch.randn(2, 4)
    results.save_vector(tmp_path, "x_mean", v, {"n_papers": 3})
    assert torch.equal(results.load_all_vectors(tmp_path)["x_mean"], v)
    assert results.vector_file(tmp_path, "x_mean").name == "vectors_x_mean.pt"
    assert torch.load(results.vector_file(tmp_path, "x_mean"))["n_papers"] == 3

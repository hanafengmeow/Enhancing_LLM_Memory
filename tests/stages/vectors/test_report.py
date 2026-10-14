"""norms.csv and the README of a vectors run (elm.stages.vectors.report)."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import report  # noqa: E402
from elm.stages.vectors.results import NORMS_FILE  # noqa: E402


def test_norms_table_one_column_per_vector():
    v = torch.ones(2, 4)
    t = report.norms_table({"a": v, "b": 2 * v})
    assert list(t.columns) == ["a", "b"] and t.index.name == "layer" and t.loc[1, "b"] == pytest.approx(4.0)


def test_norms_file_and_readme(tmp_dir):
    vectors = {"one_swap_mean": torch.ones(3, 4), "random0": 2 * torch.ones(3, 4)}
    norms = report.write_norms(tmp_dir, vectors)
    written = pd.read_csv(tmp_dir / NORMS_FILE)
    assert list(written.columns) == ["layer", "one_swap_mean", "random0"] and len(written) == 3
    assert written["random0"].iloc[0] == pytest.approx(4.0)
    text = report.write_readme(tmp_dir, vectors, {"one_swap": {"n_papers": 2, "n_skipped": 0}}, norms).read_text()
    assert "`vectors_one_swap_mean.pt`" in text and "`vectors_random0.pt`" in text and "## Norm per layer" in text

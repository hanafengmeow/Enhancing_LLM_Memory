"""The vectors stage end to end on the tiny random model and split v1 (one paper per split group)."""

import json

import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.split.results import split_file  # noqa: E402
from elm.stages.vectors import pipeline  # noqa: E402
from elm.stages.vectors.results import load_all_vectors  # noqa: E402


@pytest.mark.skipif(not split_file("v1").exists(), reason="split v1 is not on this machine")
def test_run_vectors_builds_every_vector_and_the_controls(tiny_model, tokenizer, tmp_dir, monkeypatch):
    import elm.llm.local
    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: (tiny_model, tokenizer))
    out = pipeline.run_vectors(model="qwen3-0.6b", run_dir=str(tmp_dir), split_tag="v1",
                               variants=["one_swap", "all_swap"], limit=1)
    vectors = load_all_vectors(out)
    assert set(vectors) == {f"{v}_{a}" for v in ("one_swap", "all_swap") for a in ("mean", "wmean", "median", "pca")} \
        | {"random0", "random1", "random2"}                            # no old-style cross-paper vector (decision 2026-10-13)
    assert all(v.shape == (3, 32) for v in vectors.values())
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["settings"]["step"] == "vectors"
    assert card["upstream_runs"] == ["filter/2026-10-05_qwen3-32b_full"] and card["split_name"] == "v1"
    assert (out / "norms.csv").exists() and (out / "README.md").exists()
    assert json.loads((out / "run.json").read_text())["diffs"]["one_swap"]["n_papers"] == 1

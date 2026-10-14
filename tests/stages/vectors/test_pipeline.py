"""The vectors stage end to end on the tiny random model: a toy split from a toy label run, real team items,
every file of a run, the manifest kinds, resume, and the upstream checks (elm.stages.vectors.pipeline)."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.vectors import pipeline  # noqa: E402
from elm.stages.vectors.diffs import diffs_file, load_collected  # noqa: E402
from elm.stages.vectors.results import (CHECK_COLUMNS, CHECKS_FILE, MANIFEST_COLUMNS, REAL, SHUFFLED, STATES_FILE,  # noqa: E402
                                        TYPICAL_NORM_FILE, load_manifest, load_states, load_typical_norm, load_vectors)

N_LAYERS, HIDDEN = 3, 32
GRID = {"n_shuffled": 2, "n_typical_papers": 2, "n_states_controls": 5, "split_half_repeats": 2}


@pytest.fixture()
def patched(tiny_model, tokenizer, team_items, monkeypatch):
    import elm.llm.local
    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: (tiny_model, tokenizer))
    monkeypatch.setattr(pipeline, "load_mc_team", lambda: team_items[0])


def test_select_papers_by_part_and_group(toy_runs, five_papers):
    build = pipeline.select_papers(toy_runs.split_df, "build", ["target"])
    assert [p["paper_id"] for p in build] == [p["paper_id"] for p in five_papers[:3]] and build[0]["group"] == "target"
    assert [p["paper_id"] for p in pipeline.select_papers(toy_runs.split_df, "build", ["target"], limit=2)] == \
        [five_papers[0]["paper_id"], five_papers[2]["paper_id"]]                                 # evenly spaced
    assert [p["group"] for p in pipeline.select_papers(toy_runs.split_df, "tune", ["target", "control"])] == ["target", "control"]
    margins, strong = pipeline.label_info(toy_runs.label, [p["paper_id"] for p in five_papers[:3]] + ["nope"])
    assert margins[:2] == [-1.0, -0.5] and margins[2] != margins[2] and strong == [True, False, True, False]


@pytest.mark.parametrize("method,group", [("c1", "caa"), ("c2", "open_answer")])
def test_run_vectors_writes_every_file(patched, toy_runs, five_papers, method, group):
    out = pipeline.run_vectors(method, model="qwen3-0.6b", run_dir=str(toy_runs.dir / "run"), split_tag="toy", grid=GRID)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["settings"]["method"] == method and card["n_papers"] == 3
    assert card["upstream_runs"] == [str(toy_runs.label.resolve())] and card["split_name"] == "toy"
    vectors = load_vectors(out)
    assert [v["file"] for v in vectors] == ["vectors_mean.pt", "vectors_median.pt", "vectors_pca.pt", "vectors_shuffled1.pt",
                                             "vectors_shuffled2.pt", "vectors_wmean.pt"]
    for v in vectors:
        assert v["vector"].shape == (N_LAYERS, HIDDEN) and torch.allclose(v["vector"].norm(dim=-1), torch.ones(N_LAYERS), atol=1e-4)
        assert v["method"] == method and v["n_papers"] == 3 and (v["natural_norm"] > 0).all()
    m = load_manifest(out)
    assert tuple(m.columns) == MANIFEST_COLUMNS and len(m) == 6 * N_LAYERS
    assert set(m[m["kind"] == REAL]["aggregation"]) == {"mean", "wmean", "median", "pca"} and sorted(m[m["kind"] == SHUFFLED]["seed"]) == [1] * 3 + [2] * 3
    d = load_collected(diffs_file(out, method))
    assert d["diff"].shape == (3, N_LAYERS, HIDDEN) and d["diff"].dtype == torch.bfloat16
    s = load_states(out)
    assert s["groups"] == ["target", "control"] and s["pos"].shape == (2, N_LAYERS, HIDDEN) and (out / STATES_FILE).exists()
    t = load_typical_norm(out)
    assert list(t["layer"]) == [0, 1, 2] and (t["n_papers"] == 2).all() and (t["typical_norm"] > 0).all()
    c = pd.read_csv(out / CHECKS_FILE)
    assert tuple(c.columns) == CHECK_COLUMNS and {"split_half", "separation", "cosine_aggregations"} <= set(c["check"])
    assert set(c[c["check"] == "separation"]["subset"]) == {"tune_target", "tune_control"}
    assert (out / "README.md").exists() and (out / TYPICAL_NORM_FILE).exists()
    assert "wmean" in load_vectors(out)[-1]["file"] and load_vectors(out)[-1]["tau"] in (0.5, 1.0, 2.0)


def test_run_vectors_resumes_and_compares_with_another_run(patched, toy_runs):
    first = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)
    before = load_collected(diffs_file(first, "c1"))["diff"].clone()
    again = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)
    assert torch.equal(load_collected(diffs_file(again, "c1"))["diff"], before)                # nothing recomputed
    second = pipeline.run_vectors("c2", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c2"), split_tag="toy", grid=GRID,
                                  compare_runs=[str(first)])
    c = pd.read_csv(second / CHECKS_FILE)
    assert set(c[c["check"] == "cosine_methods"]["other"]) == {f"{first}:{a}" for a in ("mean", "wmean", "median", "pca")}
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_vectors("c2", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)


def test_run_vectors_stops_before_loading_on_a_bad_upstream(toy_runs, monkeypatch):
    import elm.llm.local
    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="toy", label_run=str(toy_runs.dir / "no_such_run"))
    monkeypatch.setattr(pipeline, "load_mc_team", lambda: {})
    with pytest.raises(runs.UpstreamError, match="mc_team.jsonl is empty"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="toy")
    with pytest.raises(ValueError, match="unknown vector method"):
        pipeline.run_vectors("one_swap", model="qwen3-0.6b", split_tag="toy")

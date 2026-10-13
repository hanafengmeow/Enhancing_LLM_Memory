"""Step 3 (steer) on the tiny random model: the grid, resume, the comparison, and the script's entry point."""

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.split.results import split_file  # noqa: E402
from elm.stages.steer import pipeline as steer  # noqa: E402
from elm.stages.steer.results import BINS_FILE, COMPARISON_FILE, RESULT_KEYS, RESULTS_FILE  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def test_parse_layers():
    assert steer.parse_layers("every_4th", 10) == [0, 4, 8]
    assert steer.parse_layers("all", 3) == [0, 1, 2]
    assert steer.parse_layers(["0", "2"], 3) == [0, 2] and steer.parse_layers("1 2", 3) == [1, 2]


def test_run_steer_grid_resume_and_comparison(tiny_model, tokenizer, papers, tmp_dir):
    vecs = {"v_mean": torch.randn(N_LAYERS, HIDDEN), "random0": torch.randn(N_LAYERS, HIDDEN)}
    steer.steer_papers(tiny_model, tokenizer, tmp_dir, papers[:2], vecs, layers=[1], alphas=[0, 2.0], positions="all",
                       split="tune", max_new_tokens=4, model_id="tiny", vectors_run="x")
    rows = [json.loads(l) for l in (tmp_dir / RESULTS_FILE).read_text().splitlines()]
    assert len(rows) == 2 * (1 + 2)                                       # baseline + 2 vectors x 1 layer x 1 alpha
    assert {(r["vector"], r["layer"], r["alpha"]) for r in rows} == {("none", -1, 0.0), ("v_mean", 1, 2.0), ("random0", 1, 2.0)}
    assert all(r["logp_true_total"] is not None and r["hr2"] is not None for r in rows)
    assert all(tuple(r) == RESULT_KEYS for r in rows)
    n = len(rows)
    steer.steer_papers(tiny_model, tokenizer, tmp_dir, papers[:2], vecs, layers=[1], alphas=[0, 2.0], positions="all",
                       split="tune", max_new_tokens=4, model_id="tiny", vectors_run="x")
    assert len((tmp_dir / RESULTS_FILE).read_text().splitlines()) == n          # nothing repeated
    comp = pd.read_csv(tmp_dir / COMPARISON_FILE)
    assert set(comp.columns) >= {"vector", "layer", "alpha", "n", "open_perfect_%", "mean_hr2", "d_hr2", "mean_logp_true"}
    assert comp[comp["vector"] == "none"]["d_hr2"].iloc[0] == 0
    assert (tmp_dir / BINS_FILE).exists() and "Step 3" in (tmp_dir / "README.md").read_text()
    with pytest.raises(Exception, match="new --tag"):                     # other split -> other folder
        steer.steer_papers(tiny_model, tokenizer, tmp_dir, papers[:1], vecs, [1], [2.0], split="test", model_id="tiny", vectors_run="x")


def test_score_only_layer_screen(tiny_model, tokenizer, papers, tmp_dir):
    from elm.stages.steer.results import LAYER_COLUMNS, LAYER_FILE, SCORE_KEYS, SCORES_FILE
    vecs = {"v_mean": 30 * torch.randn(N_LAYERS, HIDDEN), "random0": 30 * torch.randn(N_LAYERS, HIDDEN)}
    steer.score_papers(tiny_model, tokenizer, tmp_dir, papers[:2], vecs, layers=[0, 1, 2], alphas=[2.0],
                       split="tune", model_id="tiny", vectors_run="x")
    rows = [json.loads(l) for l in (tmp_dir / SCORES_FILE).read_text().splitlines()]
    assert len(rows) == 2 * (1 + 2 * 3)                                   # baseline + 2 vectors x 3 layers x 1 alpha
    assert all(tuple(r) == SCORE_KEYS and r["logp_true_total"] is not None for r in rows)
    assert not (tmp_dir / RESULTS_FILE).exists()                          # nothing generated
    n = len(rows)
    steer.score_papers(tiny_model, tokenizer, tmp_dir, papers[:2], vecs, layers=[0, 1, 2], alphas=[2.0],
                       split="tune", model_id="tiny", vectors_run="x")
    assert len((tmp_dir / SCORES_FILE).read_text().splitlines()) == n      # resumable, nothing repeated
    table = pd.read_csv(tmp_dir / LAYER_FILE)
    assert tuple(table.columns) == LAYER_COLUMNS and len(table) == 1 + 2 * 3
    base = table[table["vector"] == "none"].iloc[0]
    assert base["d_logp_true"] == 0 and base["n"] == 2
    assert table["share_improved"].between(0, 1).all()
    assert list(table["d_logp_true"]) == sorted(table["d_logp_true"], reverse=True)   # largest gain first
    # the score equals the log-probability computed inside answer_with_steering for the same setting
    p = papers[0]
    total, _ = steer.score_with_steering(tiny_model, tokenizer, p, vecs["v_mean"], 1, 2.0, "all")
    full = steer.answer_with_steering(tiny_model, tokenizer, p, vecs["v_mean"], 1, 2.0, "all", 2)
    assert total == pytest.approx(full["logp_true_total"])
    with pytest.raises(Exception, match="new --tag"):                     # a score-only folder is not an answers folder
        steer.steer_papers(tiny_model, tokenizer, tmp_dir, papers[:1], vecs, [1], [2.0], split="tune", model_id="tiny", vectors_run="x")


def test_steering_changes_the_answer_and_generated_only_leaves_prompt_alone(tiny_model, tokenizer, papers):
    p = papers[0]
    v = 50 * torch.randn(N_LAYERS, HIDDEN)
    base = steer.answer_with_steering(tiny_model, tokenizer, p, None, -1, 0.0, "all", 4)
    zero = steer.answer_with_steering(tiny_model, tokenizer, p, v, 1, 0.0, "all", 4)
    assert base == zero                                                   # alpha 0 = baseline
    steered = steer.answer_with_steering(tiny_model, tokenizer, p, v, 1, 1.0, "all", 4)
    assert steered["logp_true_total"] != pytest.approx(base["logp_true_total"], abs=1e-3)
    gen_only = steer.answer_with_steering(tiny_model, tokenizer, p, v, 1, 1.0, "generated_only", 4)
    assert gen_only["logp_true_total"] != pytest.approx(base["logp_true_total"], abs=1e-3)
    assert gen_only["logp_true_total"] != pytest.approx(steered["logp_true_total"], abs=1e-3)


@pytest.mark.skipif(not split_file("v1").exists(), reason="split v1 is not on this machine")
def test_run_steer_entry_point_on_split_v1(tiny_model, tokenizer, tmp_dir, monkeypatch):
    import elm.llm.local
    from elm.stages.vectors.results import save_vector
    vec_dir = tmp_dir / "vectors_run"
    vec_dir.mkdir()
    save_vector(vec_dir, "v_mean", torch.randn(N_LAYERS, HIDDEN))
    runs.write_run_card(vec_dir, model="Qwen/Qwen3-0.6B", status="complete")    # a finished vectors run
    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: (tiny_model, tokenizer))
    out = steer.run_steer(str(vec_dir), model="qwen3-0.6b", split=["tune"], layers="1", alphas=[2],
                          run_dir=str(tmp_dir / "steer_run"), split_tag="v1", limit=1)
    rows = [json.loads(l) for l in (out / RESULTS_FILE).read_text().splitlines()]
    assert [(r["vector"], r["split"], r["alpha"]) for r in rows] == [("none", "tune", 0.0), ("v_mean", "tune", 2.0)]
    assert runs.read_run_card(out)["settings"]["vectors_run"] == str(vec_dir.resolve())
    with pytest.raises(SystemExit, match="vectors not found"):
        steer.run_steer(str(vec_dir), model="qwen3-0.6b", vectors=["nope"], split_tag="v1", limit=1)
    with pytest.raises(runs.UpstreamError, match="made with"):
        steer.run_steer(str(vec_dir), model="qwen3-32b", split_tag="v1")          # vectors of another model

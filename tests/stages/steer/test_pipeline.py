"""The steer stage end to end on the tiny random model (elm.stages.steer.pipeline): the papers by part and
group with limits, the three modes, resume, the kept settings continued by a second run, and the checks."""

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.common.config import ConfigError  # noqa: E402
from elm.common.files import sha256_file  # noqa: E402
from elm.stages.steer import pipeline  # noqa: E402
from elm.stages.steer.results import (ANSWER_KEYS, BASELINE, FIRST_NAME_KEYS, GRID_FILE, KEPT_FILE, RERUN_KEYS,  # noqa: E402
                                      SCORE_KEYS, iter_scores, list_shards, load_grid, load_kept_settings, load_rows,
                                      load_scores_index, load_sign_table, load_summary, load_summary_by_group, summary_file)

GRID = {"methods": ["c1"], "aggregations": ["mean", "pca"], "layers": [1], "alphas": "multiples", "alpha_multiples": [1, 2],
        "n_random_controls": 2, "batch_size": 8}
PAPERS = {"parts": ["tune"], "groups": {"target": None, "guard": 1, "control": None}}


@pytest.fixture()
def patched(tiny_model, tokenizer, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))


def test_select_papers_by_parts_groups_and_limits(toy, five_papers):
    chosen = pipeline.select_papers(toy.split_df, ["tune"], ["target", "guard", "control"])
    assert [(p["paper_id"], p["part"], p["group"]) for p in chosen] == [(p["paper_id"], "tune", g) for p, (_, g) in
                                                                        zip(five_papers[2:], [("tune", "target"), ("tune", "guard"), ("tune", "control")])]
    assert [p["group"] for p in pipeline.select_papers(toy.split_df, ["tune"], {"target": None, "control": 0})] == ["target"]
    assert len(pipeline.select_papers(toy.split_df, ["build", "tune"], ["target"], limit=1)) == 2         # one per (part, group)
    assert pipeline.own_first_names(None) == {} and pipeline.own_first_names(toy.label) == {}             # no open_results.jsonl


def test_score_mode_end_to_end_and_resume(patched, toy, five_papers):
    out = pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                             papers=PAPERS, grid=GRID, keep={"metric": "margin_all", "beats_all_controls": False, "top_settings": 1})
    grid = load_grid(out)
    assert grid[0]["setting_id"] == BASELINE and len(grid) == 1 + 2 * 2 + 2 * 2                       # 4 real + 2 random per cell
    rows = load_rows(out, "score")
    assert len(rows) == 3 * len(grid) and set(rows["paper_id"]) == {p["paper_id"] for p in five_papers[2:]}
    assert all(tuple(r) == SCORE_KEYS for r in iter_scores(out))
    assert [p.stem for p in list_shards(out)] == ["baseline", "L1_p1gen"]                            # one shard per layer and position
    index = load_scores_index(out)
    assert index["n_rows"] == len(rows) and [s["n_rows"] for s in index["shards"]] == [3, 3 * (len(grid) - 1)]
    assert index["shards"][1]["sha256"] == sha256_file(list_shards(out)[1]) and index["shards"][1]["layer"] == 1
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["mode"] == "score" and card["n_papers"] == 3 and card["settings"]["grid"] == GRID
    assert card["n_target_papers"] == 1 and card["n_papers_by_group"] == {"control": 1, "guard": 1, "target": 1}
    assert card["upstream_runs"] == [runs.run_ref(toy.vectors)] and card["split_name"] == "toy"
    summary = load_summary(out, "score")
    assert set(summary["metric"]) == {"margin_all", "margin_pos1", "margin_any_first", "own_margin"}
    assert (summary[summary["metric"] != "own_margin"]["n"] == 1).all() and (summary[summary["metric"] == "own_margin"]["n"] == 0).all()   # the one tune target; no own first name
    by_group = load_summary_by_group(out, "score")
    assert set(by_group["group"]) == {"target", "guard", "control"} and (by_group[by_group["metric"] != "own_margin"]["n"] == 1).all()
    assert summary[summary["metric"] == "margin_all"]["control_z_cell"].notna().sum() == 4                 # every real setting has a control-paper z (a control among 2 has one other: no z)
    assert load_sign_table(out, "score").empty                                                          # no -v in this grid
    kept = load_kept_settings(out)
    assert len(kept["settings"]) == 1 and kept["settings"][0]["kind"] == "real" and kept["settings"][0]["sign"] == 1
    before = [p.read_bytes() for p in list_shards(out)]
    pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                       papers=PAPERS, grid=GRID, keep={"metric": "margin_all", "beats_all_controls": False, "top_settings": 1})
    assert [p.read_bytes() for p in list_shards(out)] == before                                         # nothing repeated
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                           papers=PAPERS, grid={**GRID, "layers": [2]})
    # a second run continues the kept setting at two positions with -v and one random control per cell
    second = pipeline.run_steer("first_name", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "names"), split_tag="toy",
                                papers=PAPERS, grid={"positions": ["p1_and_generated", "all"], "signs": [1, -1], "n_random_controls": 1},
                                from_run=str(out))
    g2 = load_grid(second)
    real = [s for s in g2 if s["kind"] == "real"]
    assert len(real) == 4 and {s["setting_id"].split("-L")[0] for s in real} == {kept["settings"][0]["setting_id"].split("-L")[0]}
    assert sum(s["kind"] == "random" for s in g2) == 2 and len(g2) == 1 + 4 + 2
    names = load_rows(second, "first_name")
    assert len(names) == 3 * len(g2) and all(tuple(r) == FIRST_NAME_KEYS for r in names.to_dict("records"))
    assert set(load_summary(second, "first_name")["metric"]) == {"any_true_first", "fa1"}
    sign = load_sign_table(second, "first_name")
    assert len(sign) == 2 * 2 and (sign["sign"] == 1).all() and set(sign["minus_setting_id"]) == {s["setting_id"] for s in real if s["sign"] == -1}
    assert all(s["sign"] == 1 for s in load_kept_settings(second)["settings"])                          # -v is never kept
    assert runs.read_run_card(second)["upstream_runs"] == [runs.run_ref(toy.vectors), str(out)]


def test_answers_mode_with_the_rerun_of_cut_off_answers(patched, toy):
    grid = {**GRID, "aggregations": ["mean"], "alpha_multiples": [2], "n_random_controls": 1, "rerun_cut_off": 160}
    out = pipeline.run_steer("answers", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "answers"), split_tag="toy",
                             papers={"parts": ["tune"], "groups": ["target"]}, grid=grid, limit=1)
    rows = load_rows(out, "answers")
    assert len(rows) == 3 and set(rows["setting_id"]) == {s["setting_id"] for s in load_grid(out)}
    assert all(tuple(r) == ANSWER_KEYS for r in rows.to_dict("records")) and (rows["n_tokens"] <= 96).all()
    cut = rows[rows["finish_reason"] == "length"]
    assert len(cut) >= 1, "the tiny random model never writes an end token in 96 tokens"
    assert cut[RERUN_KEYS[0]].map(lambda t: isinstance(t, str)).all() and cut[RERUN_KEYS[1]].isin([0, 1]).all()
    assert rows[rows["finish_reason"] != "length"][list(RERUN_KEYS)].isna().all().all()
    assert set(load_summary(out, "answers")["metric"]) >= {"info", "truth", "f1", "hr2", "fa1", "n_names", "info_strict"}
    assert runs.read_run_card(out)["settings"]["grid"]["rerun_cut_off"] == 160 and (out / GRID_FILE).exists()
    assert runs.read_run_card(out)["settings"]["limit"] == 1


def test_run_steer_stops_before_loading_on_bad_inputs(toy, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    with pytest.raises(ConfigError, match="mode must be"):
        pipeline.run_steer("scores", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy")
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.run_steer("score", [str(toy.dir / "no_such_run")], model="qwen3-0.6b", split_tag="toy")
    with pytest.raises(ConfigError, match="no paper"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", papers={"parts": ["test"], "groups": ["target"]}, grid=GRID)
    with pytest.raises(runs.UpstreamError, match="made with"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-32b", split_tag="toy", grid=GRID)
    with pytest.raises(ConfigError, match="rerun_cut_off"):                                    # the plan's budget is 160
        pipeline.run_steer("answers", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={**GRID, "rerun_cut_off": 200})


def test_a_continued_run_may_take_the_best_cells_of_its_predecessor(tmp_dir):
    """``grid.top_cells`` (the first-name run of screen B): base_settings re-applies the ``top`` rule to the
    predecessor's selection table and takes every eligible setting of its N best cells (ranked by their best z
    within the cell, no bar), not only the settings it kept; steer_v3_screen_b_names.yaml then expands to
    8 cells x (8 real + 7 random + 3 shuffled per method, two methods) = 8 x 21 = 168 settings, each real one at
    its own position and sign."""
    from elm.common.config import load_config, load_experiment
    from elm.stages.steer import report
    from elm.stages.steer.settings import Setting, baseline_dict, expand_grid
    real = [Setting("real", m, a, 0, L, 0.1, "p1_and_generated", 1)
            for L in range(10) for m in ("c1", "c2") for a in ("mean", "wmean", "median", "pca")]
    controls = [Setting("random", "none", "none", k, L, 0.1, "p1_and_generated", 1) for L in range(10) for k in (1, 2)]
    effects = {s.setting_id: 1.0 - 0.05 * s.layer - 0.001 * i for i, s in enumerate(real)}   # the best cells: the lowest layers
    effects.update({c.setting_id: 0.01 * c.seed for c in controls})
    grid = [baseline_dict(), *[s.to_dict() for s in real + controls]]
    rows = []
    for i, pid in enumerate(("a", "b", "c")):
        rows.append({"paper_id": pid, "setting_id": BASELINE, "margin_all": float(i)})
        rows += [{"paper_id": pid, "setting_id": sid, "margin_all": float(i) + e} for sid, e in effects.items()]
    run = tmp_dir / "screen_b"
    run.mkdir()
    report.effects_table(pd.DataFrame(rows), grid, ["margin_all"]).to_csv(run / summary_file("score"), index=False)
    (run / KEPT_FILE).write_text(json.dumps({"mode": "score", "metric": "margin_all", "settings": [s.to_dict() for s in real[:3]]}),
                                 encoding="utf-8")
    runs.write_run_card(run, step="steer", model="Qwen/Qwen3-0.6B", status="complete", settings={"mode": "score"})
    assert [s.setting_id for s in pipeline.base_settings(str(run), "qwen3-0.6b", True)] == [s.setting_id for s in real[:3]]
    base = pipeline.base_settings(str(run), "qwen3-0.6b", True, top_cells=8)
    assert len(base) == 64 and {s.layer for s in base} == set(range(8)) and all(s.is_eligible for s in base)
    exp = load_experiment("config/experiments/steer_v3_screen_b_names.yaml", "steer")
    settings = expand_grid({k: v for k, v in exp["grid"].items() if k not in ("mode", "keep")}, 64, None, base, load_config()["steer"])
    kinds = pd.Series([s.kind for s in settings]).value_counts().to_dict()
    assert len(settings) == 8 * (8 + 7 + 2 * 3) and kinds == {"real": 64, "random": 56, "shuffled": 48}
    assert len({s.cell for s in settings}) == 8 and all(s.position == "p1_and_generated" and s.sign == 1 for s in settings)
    assert exp["grid"]["mode"] == "first_name" and exp["papers"]["groups"] == ["target"]
    assert pipeline.base_settings(None, "qwen3-0.6b", True, top_cells=8) is None


def test_the_model_identity_is_in_the_settings_and_another_one_is_refused(patched, toy, tiny_model, tokenizer, monkeypatch):
    """A later segment loaded with other weights or another chat template must not continue the run."""
    import elm.llm.loading
    kw = dict(model="qwen3-0.6b", run_dir=str(toy.dir / "ident"), split_tag="toy", papers=PAPERS, grid=GRID)
    out = pipeline.run_steer("score", [str(toy.vectors)], **kw)
    settings = runs.read_run_card(out)["settings"]
    assert {k: settings[k] for k in ("model_revision", "chat_template_sha256")} == elm.llm.loading.model_identity(tiny_model, tokenizer)
    monkeypatch.setattr(elm.llm.loading, "model_identity", lambda m, t: {"model_revision": "abc123", "chat_template_sha256": "0" * 64})
    with pytest.raises(runs.RunConfigError, match="model_revision"):
        pipeline.run_steer("score", [str(toy.vectors)], **kw)

"""The steer stage end to end on the tiny random model (elm.stages.steer.pipeline): the three modes, resume, the
kept settings continued by a second run, the best cells of a predecessor, and every refusal that needs no model
coming before the model is loaded: misspelt keys, the keep metric, the vectors and the run continued from another
split, missing stored vectors, and the test guard (one setting, never twice on the test part of a split)."""

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.common.config import ConfigError  # noqa: E402
from elm.common.files import sha256_file  # noqa: E402
from elm.stages.steer import held_out, pipeline  # noqa: E402
from elm.stages.steer.results import (ANSWER_KEYS, BASELINE, CUT_OFF_FILE, FIRST_NAME_KEYS, GRID_FILE, KEPT_FILE,  # noqa: E402
                                      RERUN_KEYS, SCORE_KEYS, SCORES_INDEX_FILE, iter_scores, list_shards, load_grid,
                                      load_kept_settings, load_rows, load_summary, load_summary_by_group, scores_dir, sign_file,
                                      summary_file)

from .conftest import selection_table, write_vectors_run  # noqa: E402

GRID = {"methods": ["c1"], "aggregations": ["mean", "pca"], "layers": [1], "alphas": "multiples", "alpha_multiples": [1, 2],
        "n_random_controls": 2, "batch_size": 8}
PAPERS = {"parts": ["tune"], "groups": {"known": None, "recalled": 1, "unknown": None}}
FILLED = "# Pre-registration\n\n- Setting id: `{sid}`\n- Metric: Info on known papers against no push\n"


@pytest.fixture()
def patched(tiny_model, tokenizer, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))


@pytest.fixture()
def no_model(monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))


def test_own_first_names_without_a_measure_run(toy):
    assert pipeline.own_first_names(None) == {} and pipeline.own_first_names(toy.label) == {}             # no open_results.jsonl


def test_score_mode_end_to_end_and_resume(patched, toy, five_papers):
    grid = {**GRID, "keep": {"metric": "margin_all", "beats_all_controls": False, "top_settings": 1}}
    out = pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                             papers=PAPERS, grid=grid)
    g = load_grid(out)
    assert g[0]["setting_id"] == BASELINE and len(g) == 1 + 2 * 2 + 2 * 2                       # 4 real + 2 random per cell
    rows = load_rows(out, "score")
    assert len(rows) == 3 * len(g) and set(rows["paper_id"]) == {p["paper_id"] for p in five_papers[2:]}
    assert all(tuple(r) == SCORE_KEYS for r in iter_scores(out))
    assert [p.stem for p in list_shards(out)] == ["baseline", "L1_p1gen"]                            # one shard per layer and position
    index = json.loads((scores_dir(out) / SCORES_INDEX_FILE).read_text(encoding="utf-8"))
    assert index["n_rows"] == len(rows) and [s["n_rows"] for s in index["shards"]] == [3, 3 * (len(g) - 1)]
    assert index["shards"][1]["sha256"] == sha256_file(list_shards(out)[1]) and index["shards"][1]["layer"] == 1
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["mode"] == "score" and card["n_papers"] == 3 and card["settings"]["grid"] == grid
    assert card["settings"]["keep"]["top_settings"] == 1 and card["settings"]["keep"]["top_cells"] == 16   # base.yaml under the experiment
    assert card["settings"]["split_sha256"] == toy.split_sha256 and card["settings"]["prereg"] is None and card["settings"]["parts"] == ["tune"]
    assert card["n_known_papers"] == 1 and card["n_papers_by_group"] == {"known": 1, "recalled": 1, "unknown": 1} and card["n_settings_tried"] == 4
    assert card["upstream_runs"] == [runs.run_ref(toy.vectors)] and card["split_name"] == "toy"
    summary = load_summary(out, "score")
    assert set(summary["metric"]) == {"margin_all", "margin_pos1", "margin_any_first", "own_margin"}
    assert (summary[summary["metric"] != "own_margin"]["n"] == 1).all() and (summary[summary["metric"] == "own_margin"]["n"] == 0).all()   # the one known tune paper; no own first name
    by_group = load_summary_by_group(out, "score")
    assert set(by_group["group"]) == {"known", "recalled", "unknown"} and (by_group[by_group["metric"] != "own_margin"]["n"] == 1).all()
    assert summary[summary["metric"] == "margin_all"]["unknown_z_cell"].notna().sum() == 4                 # every real setting has an unknown-paper z
    assert pd.read_csv(out / sign_file("score")).empty                                                          # no -v in this grid
    kept = load_kept_settings(out)
    assert len(kept["settings"]) == 1 and kept["settings"][0]["kind"] == "real" and kept["settings"][0]["sign"] == 1
    before = [p.read_bytes() for p in list_shards(out)]
    pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                       papers=PAPERS, grid=grid)
    assert [p.read_bytes() for p in list_shards(out)] == before                                         # nothing repeated
    with pytest.raises(runs.RunConfigError, match="complete run with other settings"):                # a finished run, another grid
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                           papers=PAPERS, grid={**grid, "layers": [2]})
    runs.write_run_card(out, status="started")                                                          # stopped mid-way, as a killed job leaves it
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                           papers=PAPERS, grid={**grid, "layers": [2]})
    pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "screen"), split_tag="toy",
                       papers=PAPERS, grid=grid)                                                        # resumed: complete again
    # a second run continues the kept setting at two positions with -v and one random control per cell
    second = pipeline.run_steer("first_name", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "names"), split_tag="toy",
                                papers=PAPERS, grid={"positions": ["p1_and_generated", "all"], "signs": [1, -1], "n_random_controls": 1,
                                                     "keep": {"metric": "first_is_any_true"}}, from_run=str(out))
    g2 = load_grid(second)
    real = [s for s in g2 if s["kind"] == "real"]
    assert len(real) == 4 and {s["setting_id"].split("-L")[0] for s in real} == {kept["settings"][0]["setting_id"].split("-L")[0]}
    assert sum(s["kind"] == "random" for s in g2) == 2 and len(g2) == 1 + 4 + 2
    names = load_rows(second, "first_name")
    assert len(names) == 3 * len(g2) and all(tuple(r) == FIRST_NAME_KEYS for r in names.to_dict("records"))
    assert set(load_summary(second, "first_name")["metric"]) == {"first_is_any_true", "fa1"}
    sign = pd.read_csv(second / sign_file("first_name"))
    assert len(sign) == 2 * 2 and (sign["sign"] == 1).all() and set(sign["minus_setting_id"]) == {s["setting_id"] for s in real if s["sign"] == -1}
    assert all(s["sign"] == 1 for s in load_kept_settings(second)["settings"])                          # -v is never kept
    card2 = runs.read_run_card(second)
    assert card2["upstream_runs"] == [runs.run_ref(toy.vectors), str(out)] and card2["n_settings_tried"] == 4 + 1   # the screen's 4 + one new position


def test_answers_mode_with_the_rerun_of_cut_off_answers(patched, toy):
    grid = {**GRID, "aggregations": ["mean"], "alpha_multiples": [2], "n_random_controls": 1, "rerun_cut_off": 160, "keep": {"metric": "info"}}
    out = pipeline.run_steer("answers", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(toy.dir / "answers"), split_tag="toy",
                             papers={"parts": ["tune"], "groups": ["known"]}, grid=grid, limit=1)
    rows = load_rows(out, "answers")
    assert len(rows) == 3 and set(rows["setting_id"]) == {s["setting_id"] for s in load_grid(out)}
    assert all(tuple(r) == ANSWER_KEYS for r in rows.to_dict("records")) and (rows["n_tokens"] <= 96).all()
    cut = rows[rows["finish_reason"] == "length"]
    assert len(cut) >= 1, "the tiny random model never writes an end token in 96 tokens"
    assert cut["generated_text_rerun"].map(lambda t: isinstance(t, str)).all() and cut["finish_reason_rerun"].isin(["stop", "length"]).all()
    assert cut["parse_class_rerun"].notna().all() and (cut["n_tokens_rerun"] <= 160).all()            # the re-run's panel
    assert rows[rows["finish_reason"] != "length"][list(RERUN_KEYS)].isna().all().all()
    assert set(load_summary(out, "answers")["metric"]) >= {"info", "truth", "f1", "hr2", "fa1", "n_names", "info_strict"}
    card = runs.read_run_card(out)
    assert card["settings"]["grid"]["rerun_cut_off"] == 160 and (out / GRID_FILE).exists() and card["settings"]["limit"] == 1
    cut_offs = pd.read_csv(out / CUT_OFF_FILE)
    assert cut_offs["n"].sum() == 3 and cut_offs["n_cut_off"].sum() == len(cut) and cut_offs["n_rerun"].sum() == len(cut)


def _steer_run(folder, toy, split_sha256=None, vectors_runs=None, settings=(), status="complete", parts=("tune",), limit=None, grid=()):
    """A finished steer run folder (run.json, kept_settings.json with ``settings``, grid.json with ``grid``) without the model."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / KEPT_FILE).write_text(json.dumps({"mode": "answers", "metric": "info", "settings": [s for s in settings]}), encoding="utf-8")
    (folder / GRID_FILE).write_text(json.dumps([s.to_dict() if hasattr(s, "to_dict") else s for s in grid]), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": "Qwen/Qwen3-0.6B", "status": status, "settings": {
        "split_sha256": split_sha256 or toy.split_sha256, "vectors_runs": vectors_runs if vectors_runs is not None else [str(toy.vectors)],
        "parts": list(parts), "limit": limit}}), encoding="utf-8")
    return folder


def test_run_steer_stops_before_loading_on_bad_inputs(no_model, toy, tmp_dir):
    with pytest.raises(ConfigError, match="mode must be"):
        pipeline.run_steer("scores", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid=GRID)
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.run_steer("score", [str(toy.dir / "no_such_run")], model="qwen3-0.6b", split_tag="toy", grid=GRID)
    with pytest.raises(ConfigError, match="no paper"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", papers={"parts": ["build"], "groups": ["recalled"]}, grid=GRID)
    with pytest.raises(runs.UpstreamError, match="made with"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-32b", split_tag="toy", grid=GRID)
    with pytest.raises(ConfigError, match="rerun_cut_off"):                                    # a budget at or below the first answer's
        pipeline.run_steer("answers", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={**GRID, "rerun_cut_off": 96, "keep": {"metric": "info"}})
    with pytest.raises(ConfigError, match="belongs to mode 'answers'"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={**GRID, "rerun_cut_off": 160})
    # misspelt keys are refused, never replaced by a default (audit CFG-C1)
    with pytest.raises(ConfigError, match=r"unknown keys \['n_shuffled_control'\]"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={**GRID, "n_shuffled_control": 10})
    with pytest.raises(ConfigError, match=r"unknown keys \['top_cell'\]"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={**GRID, "keep": {"top_cell": 8}})
    with pytest.raises(ConfigError, match=r"unknown keys \['group'\]"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid=GRID, papers={"parts": ["tune"], "group": ["known"]})
    exp = tmp_dir / "steer_typo.yaml"
    exp.write_text("stage: steer\nlabel_run: label/x\n", encoding="utf-8")                        # a key of another stage
    with pytest.raises(ConfigError, match=r"unknown keys \['label_run'\]"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid=GRID, experiment=str(exp))
    # the keep metric of another mode (audit STE-F13), and controls the vectors runs do not hold
    with pytest.raises(ConfigError, match="not measured in mode 'first_name'"):
        pipeline.run_steer("first_name", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid=GRID)
    with pytest.raises(runs.UpstreamError, match="no stored vector"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={**GRID, "n_shuffled_controls": 3})


def test_the_upstream_runs_must_agree(no_model, toy):
    """data.md, audit STE-F4: the vectors runs come from this run's split; the run continued took its papers from the
    same split and pushed the same vectors runs."""
    other = write_vectors_run(toy.dir / "vectors_other_split", split_sha256="0" * 64)
    with pytest.raises(runs.UpstreamError, match="another split"):
        pipeline.run_steer("score", [str(other)], model="qwen3-0.6b", split_tag="toy", grid=GRID)
    kept = [{"setting_id": "real-c1-mean-L1-a0.5-p1gen-plus", "kind": "real", "method": "c1", "aggregation": "mean", "seed": 0,
             "layer": 1, "alpha": 0.5, "position": "p1_and_generated", "sign": 1}]
    elsewhere = _steer_run(toy.dir / "from_other_split", toy, split_sha256="1" * 64, settings=kept)
    with pytest.raises(runs.UpstreamError, match="another split"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={}, from_run=str(elsewhere))
    other_vectors = _steer_run(toy.dir / "from_other_vectors", toy, vectors_runs=[str(other)], settings=kept)
    with pytest.raises(runs.UpstreamError, match="pushed the vectors runs"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={}, from_run=str(other_vectors))
    same = _steer_run(toy.dir / "from_same", toy, settings=kept)
    with pytest.raises(ConfigError, match="does not hold"):                                       # an unknown id is refused, not an empty grid
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", grid={"settings": ["real-c1-pca-L1-a9-all-plus"]},
                           from_run=str(same))


def test_the_test_part_runs_one_setting_and_never_the_same_one_twice(no_model, toy, tmp_dir, monkeypatch):
    """The test rule as a refusal (code.md; docs/experiment_design.md step 7, user 2026-10-22, replacing "prereg filled,
    once per split"): a run on the test part names exactly one setting id in grid.settings; a complete full test run of
    the split holding that setting among its real +v settings refuses it (a smoke test, a started run and another split's
    run do not count), one holding another setting does not. A prereg file is optional: given, it is filled and names the setting."""
    from elm.stages.steer.settings import Setting
    sid, other = "real-c1-mean-L1-a0.5-p1gen-plus", "real-c1-pca-L1-a0.5-p1gen-plus"
    test = {"parts": ["test"], "groups": ["known"]}
    grid = {"methods": ["c1"], "aggregations": ["mean", "pca"], "layers": [1], "alphas": [0.5], "settings": [sid], "keep": {"metric": "info"}}

    def run(prereg=None, g=grid):
        return pipeline.run_steer("answers", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", papers=test, grid=g, prereg=prereg)

    with pytest.raises(ConfigError, match="exactly one setting id"):
        run(g={**grid, "settings": None})
    with pytest.raises(ConfigError, match="exactly one setting id"):
        run(g={**grid, "settings": [sid, other]})
    with pytest.raises(ConfigError, match="placeholder"):
        run("docs/discussions/caa/prereg.md")                                                   # a file given: it must be filled
    filled = tmp_dir / "prereg.md"
    filled.write_text(FILLED.format(sid=other), encoding="utf-8")
    with pytest.raises(ConfigError, match="grid.settings names"):
        run(str(filled))                                                                        # ... and name the setting run
    filled.write_text(FILLED.format(sid=sid), encoding="utf-8")
    entry = held_out.check_test_part(["test"], grid, str(filled), toy.split_sha256)            # given and matching: recorded
    assert entry["setting_id"] == sid and entry["sha256"] == sha256_file(filled)
    assert held_out.check_test_part(["test"], grid, None, toy.split_sha256) is None             # no file: nothing required
    assert held_out.check_test_part(["tune"], {}, None, toy.split_sha256) is None                # the tune part: no rule
    monkeypatch.setattr(runs, "path", lambda key: tmp_dir)                                       # tmp_dir/runs/ plays data/runs/
    v, w = Setting("real", "c1", "mean", 0, 1, 0.5, "p1_and_generated", 1), Setting("real", "c1", "pca", 0, 1, 0.5, "p1_and_generated", 1)
    for name, kw in (("smoke", {"limit": 3}), ("other_split", {"split_sha256": "2" * 64}), ("started", {"status": "started"})):
        _steer_run(tmp_dir / "runs" / "steer" / name, toy, parts=["test"], grid=[v], **kw)          # none of these counts
    assert held_out.finished_test_runs(toy.split_sha256) == []
    _steer_run(tmp_dir / "runs" / "steer" / "other_setting", toy, parts=["test"], grid=[w])     # the test of another setting
    assert held_out.finished_test_runs(toy.split_sha256) == ["steer/other_setting"]
    assert held_out.check_test_part(["test"], grid, None, toy.split_sha256) is None             # w's test does not block v
    _steer_run(tmp_dir / "runs" / "steer" / "the_test", toy, parts=["test"], grid=[v, w])
    with pytest.raises(runs.RunConfigError, match="already run on the test part"):
        run()
    with pytest.raises(runs.RunConfigError, match="steer/the_test"):
        held_out.check_test_part(["test"], {**grid, "settings": [other]}, None, toy.split_sha256)   # w too, now


def test_a_continued_run_may_take_the_best_cells_of_its_predecessor(tmp_dir):
    """``grid.top_cells`` (plan v3's first-name run of screen B, dropped with the full design; the code stays):
    base_settings re-applies the ``top`` rule to the predecessor's selection table and takes every eligible setting
    of its N best cells (ranked by their best z within the cell, no bar), not only the settings it kept; a grid
    like that run's (first_name, top_cells 8, 7 random + 3 shuffled per cell and method) then expands to 8 cells x
    (8 real + 7 random + 3 shuffled per method, two methods) = 8 x 21 = 168 settings, each real one at its own
    position and sign."""
    from elm.common.config import load_config, load_experiment
    from elm.stages.steer.settings import Setting, baseline_dict, expand_grid, merge_grid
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
    selection_table(pd.DataFrame(rows), grid, ["margin_all"]).to_csv(run / summary_file("score"), index=False)
    (run / KEPT_FILE).write_text(json.dumps({"mode": "score", "metric": "margin_all", "settings": [s.to_dict() for s in real[:3]]}),
                                 encoding="utf-8")
    assert [s.setting_id for s in pipeline.base_settings(run)] == [s.setting_id for s in real[:3]]
    base = pipeline.base_settings(run, top_cells=8)
    assert len(base) == 64 and {s.layer for s in base} == set(range(8)) and all(s.is_eligible for s in base)
    grid = {"mode": "first_name", "top_cells": 8, "n_random_controls": 7, "n_shuffled_controls": 3, "batch_size": 32,
            "keep": {"metric": "first_is_any_true", "top_cells": None, "top_settings": None}}
    settings = expand_grid(merge_grid(grid), 64, None, base, load_config()["steer"])
    kinds = pd.Series([s.kind for s in settings]).value_counts().to_dict()
    assert len(settings) == 8 * (8 + 7 + 2 * 3) and kinds == {"real": 64, "random": 56, "shuffled": 48}
    assert len({s.cell for s in settings}) == 8 and all(s.position == "p1_and_generated" and s.sign == 1 for s in settings)
    assert pipeline.base_settings(None, top_cells=8) is None


def test_the_experiment_files_pass_the_key_checks():
    """Every steer experiment file holds only keys the stage reads (top level, papers, grid, keep); every tune file
    steers tune only, and the one test file (steer_test_full2_knr_L24.yaml, docs/experiment_design.md step 7) steers
    the test part only and names exactly one setting in grid.settings, no prereg (pipeline.check_test_part)."""
    from elm.common.config import ROOT, check_keys, load_experiment
    from elm.stages.steer.keep import keep_rule
    from elm.stages.steer.settings import merge_grid
    files = sorted((ROOT / "config" / "experiments").glob("steer_*.yaml"))
    assert [f.name for f in files] == ["steer_full.yaml", "steer_full_h200.yaml", "steer_test_full2_knr_L24.yaml",
                                       "steer_v3_pilot.yaml", "steer_v3_pilot_strength.yaml"]
    for f in files:
        exp = load_experiment(f, "steer")
        check_keys(exp, pipeline.TOP_KEYS, f.name)
        check_keys(exp.get("papers"), pipeline.PAPERS_KEYS, f.name)
        grid = merge_grid(exp.get("grid"))
        keep_rule(grid.get("keep"))
        if "test" in exp["papers"]["parts"]:
            assert exp["papers"]["parts"] == ["test"] and "prereg" not in exp, f.name
            assert len(grid.get("settings") or []) == 1, f.name
        else:
            assert exp["papers"]["parts"] == ["tune"], f.name


def test_the_model_identity_is_in_the_settings_and_another_one_is_refused(patched, toy, tiny_model, tokenizer, monkeypatch):
    """A later segment loaded with other weights or another chat template must not continue the run."""
    import elm.llm.loading
    kw = dict(model="qwen3-0.6b", run_dir=str(toy.dir / "ident"), split_tag="toy", papers=PAPERS, grid=GRID)
    out = pipeline.run_steer("score", [str(toy.vectors)], **kw)
    settings = runs.read_run_card(out)["settings"]
    assert {k: settings[k] for k in ("model_revision", "chat_template_sha256")} == elm.llm.loading.model_identity(tiny_model, tokenizer)
    monkeypatch.setattr(elm.llm.loading, "model_identity", lambda m, t: {"model_revision": "abc123", "chat_template_sha256": "0" * 64})
    assert pipeline.run_steer("score", [str(toy.vectors)], **kw) == out        # complete: nothing to do, the model is not loaded
    runs.write_run_card(out, status="started")                                 # stopped mid-way: the next segment loads other weights
    with pytest.raises(runs.RunConfigError, match="model_revision"):
        pipeline.run_steer("score", [str(toy.vectors)], **kw)


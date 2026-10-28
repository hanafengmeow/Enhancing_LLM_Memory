"""Several steer runs read as one look (elm.stages.analysis.steer_runs) on the toy runs of test_steer_partial.py: the
first run (layers 0-3, cut in the middle) with a second, complete run at other layers; the runs must agree on their
model, split, papers, vectors runs and strengths; a layer finished in two runs is refused; a cell cut off in one run
gives way to the run that finished it; a run of the test part is refused (tests moved here from test_steer_partial.py
on 2026-10-27 with the code they test, unchanged)."""

import json

import pandas as pd
import pytest

from elm.common import runs
from elm.stages.analysis import pipeline, steer_effects, steer_runs
from elm.stages.analysis.results import ALL, SETTINGS, load_entry

from .test_steer_partial import sid, toy_grid, toy_papers, write_steer_run


def _look(tmp_dir, first, second, out="out"):
    return pipeline.run_analysis(steer_runs=[{"run": str(first), "shards": 2}, {"run": str(second), "shards": 2}], metrics=["m"],
                                 pool_layers=1, papers=toy_papers(), run_dir=tmp_dir / out)


def test_two_runs_with_other_layers_are_read_as_one_look(tmp_dir):
    """The first toy run (layers 0-3, cut in the middle) and a second, complete one at layers 4 and 5: every table
    holds both runs, each against its own baseline; the second run's cells are all finished; the pooled controls of a
    cell never cross a run (layer 4's pool within 1 is layers 4 and 5, not layer 3 of the other run)."""
    first = write_steer_run(tmp_dir / "a")
    second = write_steer_run(tmp_dir / "b", layers=(4, 5), complete=True, run_name="2026-10-19_qwen3-32b_toy_h200")
    out = pipeline.run_analysis(steer_runs=[{"run": str(first), "shards": 2}, {"run": str(second), "shards": 2}], metrics=["m", "info"],
                                pool_layers=1, papers=toy_papers(), run_dir=tmp_dir / "out")
    card = json.loads((out / "run.json").read_text())
    p = card["partial"]
    assert [r["run"] for r in p["runs"]] == [str(first.resolve()), str(second.resolve())] and len(card["upstream_runs"]) == 4
    assert (p["n_settings"], p["n_finished"], p["n_cells"], p["n_cells_finished"]) == (41 + 21, 25 + 21, 8 + 4, 4 + 4)
    assert p["runs"][1]["n_cells_finished"] == 4 and {c["run"] for c in p["finished_cells"]} == {str(first.resolve()), str(second.resolve())}
    s = load_entry(out, "E5", SETTINGS)
    assert set(s["run"]) == {str(first.resolve()), str(second.resolve())} and (s[s["setting_id"] == "baseline"]["run"].value_counts() == 10).all()
    c = load_entry(out, "E5").set_index(["run", "group", "metric", "setting_id"])
    l4 = c.loc[(str(second.resolve()), ALL, "m", sid("real", "c1", "mean", 0, 4, 1))]
    assert l4["effect"] == pytest.approx(0.3) and l4["pooled_layers"] == "4;5" and l4["n_controls_pooled"] == 6
    assert sorted(set(c.reset_index()["layer"])) == [0, 1, 2, 4, 5]
    readme = (out / "README.md").read_text()
    assert "2 steer run(s)" in readme and "## Steer run `" in readme and readme.count("| p1_and_generated | 1 |") == 2
    assert sorted(f.name for f in (out / "figures").iterdir()) == ["README.md", "layer_curves_info_known.png", "layer_curves_m_known.png",
                                                                    "layer_curves_m_recalled.png"]


def test_a_layer_with_an_unfinished_cell_in_one_run_and_finished_in_the_other_is_read(tmp_dir):
    """The A100 run of 2026-10-26: layer 36 had 6 settings finished but no finished cell, the H200 run had layer 36
    complete. Such cut-off settings are no conflict and are left out; the layer comes from the run that finished it.
    Toy: the first run loses the random direction of seed 2 at layer 1, 1x, so layer 1 keeps finished settings but no
    finished cell (its 2x cell misses the same control); the second run is complete at layer 1."""
    cut = sid("random", "none", "none", 2, 1, 1)
    first = write_steer_run(tmp_dir / "a", rows_of=lambda k, rows: [r for r in rows if r["setting_id"] != cut])
    second = write_steer_run(tmp_dir / "b", layers=(1,), complete=True, run_name="2026-10-19_qwen3-32b_toy_h200")
    out = pipeline.run_analysis(steer_runs=[{"run": str(first), "shards": 2}, {"run": str(second), "shards": 2}], metrics=["m"],
                                pool_layers=0, papers=toy_papers(), run_dir=tmp_dir / "out")
    s = load_entry(out, "E5", SETTINGS)
    real = s[s["setting_id"] != "baseline"]
    assert set(real.loc[real["layer"] == 1, "run"]) == {str(second.resolve())}
    assert set(real.loc[real["layer"] == 0, "run"]) == {str(first.resolve())}


def test_a_layer_finished_in_two_runs_is_refused(tmp_dir):
    first = write_steer_run(tmp_dir / "a")
    same = write_steer_run(tmp_dir / "b", layers=(1, 4), complete=True, run_name="2026-10-19_qwen3-32b_toy_h200")
    with pytest.raises(runs.UpstreamError, match="layer 1 is finished in both"):
        pipeline.run_analysis(steer_runs=[{"run": str(first), "shards": 2}, {"run": str(same), "shards": 2}], metrics=["m"],
                              pool_layers=1, papers=toy_papers(), run_dir=tmp_dir / "out")
    assert not (tmp_dir / "out").exists()
    third = write_steer_run(tmp_dir / "c", layers=(4,), complete=True, run_name="2026-10-19_qwen3-32b_toy_other")
    for k in (1, 2):
        d = third.with_name(f"{third.name}.shard{k}of2")
        card = json.loads((d / "run.json").read_text())
        card["model"] = "Other/Model"
        (d / "run.json").write_text(json.dumps(card))
    with pytest.raises(runs.UpstreamError, match="different models"):
        pipeline.run_analysis(steer_runs=[{"run": str(first), "shards": 2}, {"run": str(third), "shards": 2}], metrics=["m"],
                              pool_layers=1, papers=toy_papers(), run_dir=tmp_dir / "out2")


def test_runs_that_differ_in_split_papers_vectors_or_strengths_are_refused(tmp_dir):
    """The review of 2026-10-27 (AC-3): a second run on another split, with other papers, another vectors run or other
    strength multiples was accepted and drawn on the same curve; each is refused now, naming the key."""
    first = write_steer_run(tmp_dir / "a")
    cases = {"split_sha256": lambda k, s: {**s, "split_sha256": "0" * 64},
             "papers.parts": lambda k, s: {**s, "papers": {**s["papers"], "parts": ["tune", "build"]}},
             "papers.groups": lambda k, s: {**s, "papers": {**s["papers"], "groups": ["known"]}},
             "papers.limit": lambda k, s: {**s, "papers": {**s["papers"], "limit": 3}},
             "vectors_runs": lambda k, s: {**s, "vectors_runs": ["vectors/caa/2026-10-18_qwen3-32b_other"]},
             "grid.alphas": lambda k, s: {**s, "grid": {**s["grid"], "alphas": [0.01, 0.02]}},
             "grid.alpha_multiples": lambda k, s: {**s, "grid": {**s["grid"], "alpha_multiples": [3, 7]}}}
    assert set(cases) == {".".join(k) if isinstance(k, tuple) else k for k in steer_runs.AGREE_KEYS}   # one case per key
    for i, (key, change) in enumerate(cases.items()):
        other = write_steer_run(tmp_dir / f"b{i}", layers=(4, 5), complete=True, settings_of=change, run_name=f"2026-10-19_qwen3-32b_toy_h200{i}")
        with pytest.raises(runs.UpstreamError, match=f"differ in {key}"):
            _look(tmp_dir, first, other, out=f"out{i}")
        assert not (tmp_dir / f"out{i}").exists()


def test_a_steer_run_of_the_test_part_is_refused(tmp_dir):
    """E5 resamples papers, the evaluate stage author blocks (2,274 known test papers in 1,520 blocks): a look at a run
    of the test part is refused (review of 2026-10-27, AC-8; docs/decisions.md)."""
    run = write_steer_run(tmp_dir / "a", part="test")          # its split, its card and its rows: test papers
    with pytest.raises(runs.UpstreamError, match="reads the test part"):
        pipeline.run_analysis(steer_runs=[{"run": str(run), "shards": 2}], metrics=["m"], pool_layers=1, papers=toy_papers(),
                              run_dir=tmp_dir / "out")


def test_a_cell_with_shuffled_vectors_of_two_methods_is_refused():
    """The evaluate stage judges a setting against the shuffled vectors of its own method; a per-cell condition cannot,
    so a cell holding shuffled vectors of two methods is refused (review of 2026-10-27, AC-7)."""
    grid = toy_grid((0,))
    grid.append({**[g for g in grid if g["kind"] == "shuffled"][0], "setting_id": "shuffled-c2-mean-s1-L0-x1", "method": "c2"})
    store = steer_effects.PaperEffects([g["setting_id"] for g in grid], ["p1"], [{"paper_id": "p1", "m": 1.0}], ["m"])
    boot = steer_effects.Bootstrap(10, 0, 0.95)
    with pytest.raises(runs.UpstreamError, match="label-shuffled vectors of the methods"):
        steer_effects.controls_conditions(store, grid, [(0, 0.01, "p1_and_generated")], {ALL: [0]}, boot)
    single = toy_grid((0,))
    conditions, fields = steer_effects.controls_conditions(store, single, [(0, 0.01, "p1_and_generated")], {ALL: [0]}, boot)
    assert list(fields) == ["L0-a0.01-p1gen:controls"]

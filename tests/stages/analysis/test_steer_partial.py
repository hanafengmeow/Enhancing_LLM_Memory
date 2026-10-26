"""E5 (stages/analysis/steer_partial.py) on a toy steer run of 2 shards written by the test: 6 tune papers (3 known, 1
notsure, 1 recalled, 1 unknown; shard 1 holds p1, p3, p5, shard 2 p2, p4, p6), layers 0-3 x strengths 1 and 2 (multiples
of a natural norm that differs per layer, so one strength has another alpha at each layer), per cell 2 real vectors
(mean, pca), 2 random directions and 1 label-shuffled vector. Every answer's m is the paper's own base plus the
setting's effect, so each paired effect is known by hand; info = m / 10.

What the shards hold, as a run cut in the middle would: strength 1 is finished at layers 0, 1 and 2; strength 2 at layer
0; strength 2 at layer 1 lacks one control (random s2, never written: the cell is not read although its other 4 settings
are finished); the mean vector of strength 2 at layer 2 is written in shard 1 only (being written: left out); layer 3
has not started. Shard 1 holds a repeated row and a torn last line (the row being written); shard 2 is compressed.

A second toy run (``layers`` 4 and 5, ``complete``: every setting written) stands for the H200 run read together with
the first: the same papers, its own baseline, other layers."""

import gzip
import json
import math

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ConfigError, splits_dir
from elm.common.files import sha256_file
from elm.stages.analysis import pipeline, steer_partial
from elm.stages.analysis.results import ALL, CONTROLS, SETTINGS, entry_file, load_entry
from elm.stages.split.results import PART_COLUMNS, SPLIT_FILE

GROUPS = {"p1": "known", "p2": "known", "p3": "known", "p4": "notsure", "p5": "recalled", "p6": "unknown"}
NORM = {0: 0.01, 1: 0.02, 2: 0.03, 3: 0.04, 4: 0.05, 5: 0.06}   # the natural norm per layer: alpha = multiple x norm
KINDS = (("real", "c1", "mean", 0), ("real", "c1", "pca", 0), ("random", "none", "none", 1), ("random", "none", "none", 2),
         ("shuffled", "c1", "mean", 1))
# The effect of every setting of strength 1 on m, by layer: (mean, pca, random s1, random s2, shuffled).
EFFECT_X1 = {0: (0.45, 0.01, 0.00, 0.05, 0.40), 1: (0.25, 0.50, 0.10, 0.20, 0.30), 2: (0.0, 0.0, 0.10, 0.20, 0.26),
             3: (0.0,) * 5, 4: (0.30, 0.10, 0.00, 0.20, 0.10), 5: (0.2,) * 5}
TOY_LAYERS = (0, 2, 1, 3)                                        # coarse to fine, as the run goes


def sid(kind, method, agg, seed, layer, mult):
    return f"{kind}-{method}-{agg}-s{seed}-L{layer}-x{mult}"


def toy_grid(layers=TOY_LAYERS):
    grid = [{"setting_id": "baseline", "kind": "baseline", "method": "none", "aggregation": "none", "seed": 0, "layer": -1,
             "alpha": 0.0, "position": "none", "sign": 0}]
    for layer in layers:
        for mult in (1, 2):
            for kind, method, agg, seed in KINDS:
                grid.append({"setting_id": sid(kind, method, agg, seed, layer, mult), "kind": kind, "method": method,
                             "aggregation": agg, "seed": seed, "layer": layer, "alpha": mult * NORM[layer],
                             "position": "p1_and_generated", "sign": 1})
    return grid


def effect_of(s: dict) -> float:
    if s["setting_id"] == "baseline":
        return 0.0
    i = KINDS.index((s["kind"], s["method"], s["aggregation"], s["seed"]))
    return EFFECT_X1[s["layer"]][i] if round(s["alpha"] / NORM[s["layer"]]) == 1 else 1.0 + 0.1 * i


def written(s: dict, shard: int, complete: bool = False) -> bool:
    """Which settings each shard has written (module docstring); ``complete``: every one."""
    L, mult = s["layer"], round(s["alpha"] / NORM[s["layer"]]) if s["layer"] >= 0 else 0
    if complete or s["setting_id"] == "baseline" or (mult == 1 and L <= 2) or (mult == 2 and L == 0):
        return True
    if mult == 2 and L == 1:
        return not (s["kind"] == "random" and s["seed"] == 2)
    return mult == 2 and L == 2 and s["aggregation"] == "mean" and s["kind"] == "real" and shard == 1


def row(pid: str, s: dict) -> dict:
    base = int(pid[1:])
    m = base + effect_of(s) + (1.0 if (pid == "p6" and s["aggregation"] == "pca" and s["layer"] == 1 and s["kind"] == "real"
                                       and round(s["alpha"] / NORM[1]) == 1) else 0.0)
    r = {"paper_id": pid, "setting_id": s["setting_id"], "generated_text": "x", "finish_reason": "stop", "m": m, "info": m / 10}
    if s["setting_id"] == sid("real", "c1", "mean", 0, 1, 1) and pid == "p1":
        r["m"] = None                                            # a NaN value: p1 left out of m for this setting
    if s["setting_id"] == sid("random", "none", "none", 1, 1, 1):
        r["info"] = math.nan                                     # a control without an info effect
    return r


def toy_papers():
    return [{"paper_id": pid, "title": f"T {pid}", "year": 2020, "field": "biology", "citations": 1, "citation_bin": "0-2",
             "authors": ["A. B"]} for pid in GROUPS]


def write_split(name: str) -> str:
    folder = splits_dir() / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"paper_id": p, "citation_bin": "0-2", "group": g, "block_id": i, "part": "tune"} for i, (p, g) in
                  enumerate(GROUPS.items())], columns=list(PART_COLUMNS)).to_csv(folder / SPLIT_FILE, index=False)
    return sha256_file(folder / SPLIT_FILE)


def write_steer_run(folder, rows_of=None, settings_of=None, layers=TOY_LAYERS, complete=False, run_name="2026-10-18_qwen3-32b_toy"):
    """The two shard folders next to the plain run folder (not written: the run is not merged); returns the plain one.
    ``rows_of`` / ``settings_of`` (shard, rows or settings) -> what that shard holds instead; ``layers`` and ``complete``
    (every setting written): the second toy run."""
    folder.mkdir(parents=True, exist_ok=True)
    name = f"toy-e5-{abs(hash(str(folder.resolve())))}"         # the throwaway splits folder is shared by the session
    sha = write_split(name)
    plain = folder / "steer" / run_name
    grid = toy_grid(layers)
    for k in (1, 2):
        d = plain.with_name(f"{plain.name}.shard{k}of2")
        d.mkdir(parents=True)
        settings = {"step": "steer", "mode": "answers", "split_tag": name, "split_sha256": sha, "parts": ["tune"], "limit": None,
                    "papers": {"parts": ["tune"], "groups": ["known", "notsure", "recalled", "unknown"], "limit": None},
                    "grid": {"alphas": "multiples", "alpha_multiples": [1, 2]}, "defaults": {"alphas": "multiples"},
                    "shard": {"k": k, "n": 2}}
        card = {"run_id": d.name, "step": "steer", "model": "Qwen/Qwen3-32B", "status": "started", "shard": {"k": k, "n": 2},
                "settings": (settings_of or (lambda k, s: s))(k, settings)}
        (d / "run.json").write_text(json.dumps(card), encoding="utf-8")
        (d / "grid.json").write_text(json.dumps(grid, indent=1), encoding="utf-8")
        papers = list(GROUPS)[k - 1::2]
        rows = [row(p, s) for s in grid if written(s, k, complete) for p in papers]
        rows = (rows_of or (lambda k, r: r))(k, rows)
        lines = "".join(json.dumps(r) + "\n" for r in rows)
        if k == 1:
            lines += json.dumps(rows[3]) + "\n" + '{"paper_id": "p1", "setting_'      # a repeated row, then the torn tail
            (d / "answers.jsonl").write_text(lines, encoding="utf-8")
        else:
            with gzip.open(d / "answers.jsonl.gz", "wt", encoding="utf-8") as f:
                f.write(lines)
    return plain


def _run(folder, pool_layers=1, **kw):
    plain = write_steer_run(folder, **kw)
    return pipeline.run_analysis(steer_run=str(plain), shards=2, metrics=["m", "info"], pool_layers=pool_layers,
                                 papers=toy_papers(), run_dir=folder / "out")


def test_only_settings_and_cells_finished_in_every_shard_are_read(tmp_dir):
    out = _run(tmp_dir)
    card = json.loads((out / "run.json").read_text())
    p = card["partial"]
    assert (p["n_settings"], p["n_finished"], p["n_being_written"], p["n_not_started"]) == (41, 25, 1, 15)
    assert (p["n_cells"], p["n_cells_finished"]) == (8, 4)
    assert [(c["layer"], c["strength"]) for c in p["finished_cells"]] == [(0, 1), (0, 2), (2, 1), (1, 1)]
    r = p["runs"][0]
    assert len(p["runs"]) == 1 and r["n_papers_by_group"] == {"known": 3, "notsure": 1, "recalled": 1, "unknown": 1} and r["n_papers"] == 6
    assert [s["n_repeated"] for s in r["shards"]] == [1, 0] and card["checks"]["E5"]["n_baseline_papers"] == 6
    assert card["settings"]["steer_runs"] == [{"run": r["run"], "shards": 2}] and card["settings"]["n_bootstrap"] == 2000
    settings = load_entry(out, "E5", SETTINGS)
    ids = set(settings["setting_id"])
    assert sid("real", "c1", "mean", 0, 2, 2) not in ids                        # written in shard 1 only: left out
    assert sid("real", "c1", "mean", 0, 1, 2) not in ids                        # finished, but its cell misses a control: left out (2026-10-26)
    cells = load_entry(out, "E5")
    assert set(zip(cells["layer"], cells["strength"])) == {(0, 1), (0, 2), (2, 1), (1, 1)}   # not (1, 2): a control missing
    assert set(cells["aggregation"]) == {"mean", "pca"} and set(cells["group"]) == {ALL, *GROUPS.values()}
    assert set(cells["run"]) == set(settings["run"]) == {r["run"]}
    readme = (out / "README.md").read_text()
    assert "partial look at unfinished runs, no conclusion" in readme and "| p1_and_generated | 1 | 0, 2, 1 |" in readme
    assert "known 3, notsure 1, recalled 1, unknown 1" in readme and "`p_pooled`" in readme and "`control_sd`" in readme
    assert "`ci_low`" in readme and "`figures/layer_curves_m_known.png`" in readme


def test_effects_are_paired_against_the_baseline_and_nan_leaves_a_paper_out(tmp_dir):
    s = load_entry(_run(tmp_dir), "E5", SETTINGS).set_index(["group", "metric", "setting_id"])
    mean_l1 = sid("real", "c1", "mean", 0, 1, 1)
    assert s.loc[(ALL, "m", mean_l1), "effect"] == pytest.approx(0.25) and s.loc[(ALL, "m", mean_l1), "n"] == 5
    assert s.loc[(ALL, "info", mean_l1), "n"] == 6 and s.loc[(ALL, "info", mean_l1), "effect"] == pytest.approx(0.025)
    assert s.loc[("known", "m", mean_l1), "n"] == 2                            # p1's m is NaN
    pca_l1 = sid("real", "c1", "pca", 0, 1, 1)
    assert s.loc[("unknown", "m", pca_l1), "effect"] == pytest.approx(1.5)    # p6 gains 1 more under this setting
    assert s.loc[(ALL, "m", pca_l1), "effect"] == pytest.approx(0.5 + 1 / 6)
    assert s.loc[(ALL, "m", "baseline"), "effect"] == 0 and s.loc[(ALL, "m", "baseline"), "mean"] == pytest.approx(3.5)
    assert s.loc[(ALL, "m", mean_l1), "strength"] == 1 and s.loc[(ALL, "m", mean_l1), "alpha"] == pytest.approx(0.02)


def test_runs_that_do_not_fit_are_refused(tmp_dir):
    other = lambda k, s: {**s, "grid": {**s["grid"], "batch_size": 64 * k}}
    with pytest.raises(runs.UpstreamError, match="other settings"):
        _run(tmp_dir / "a", settings_of=other)
    stray = lambda k, rows: rows + [{**rows[0], "paper_id": "p2"}] if k == 1 else rows
    with pytest.raises(runs.UpstreamError, match="outside its share"):
        _run(tmp_dir / "b", rows_of=stray)
    no_base = lambda k, rows: [r for r in rows if not (k == 2 and r["setting_id"] == "baseline" and r["paper_id"] == "p4")]
    with pytest.raises(runs.UpstreamError, match="baseline"):
        _run(tmp_dir / "c", rows_of=no_base)
    resplit = lambda k, s: {**s, "split_sha256": "0" * 64}
    with pytest.raises(runs.UpstreamError, match="split"):
        _run(tmp_dir / "d", settings_of=resplit)
    with pytest.raises(runs.UpstreamError, match="not started"):
        pipeline.run_analysis(steer_run=str(tmp_dir / "steer" / "none"), shards=2, metrics=["m"], pool_layers=2, run_dir=tmp_dir / "o")


def test_options_are_checked():
    assert steer_partial.check_options(["info", "m"], 2) == (["info", "m"], 2)
    for metrics, pool in (([], 2), (["names"], 2), ("m", 2), (["m"], -1), (["m"], True)):
        with pytest.raises(ConfigError):
            steer_partial.check_options(metrics, pool)
    assert steer_partial.check_steer_runs([{"run": "steer/a", "shards": 4}]) == [{"run": "steer/a", "shards": 4}]
    for items in ([], "steer/a", [{"run": "steer/a"}], [{"run": "steer/a", "shards": 4, "x": 1}], [{"run": "steer/a", "shards": 1}],
                  [{"run": "steer/a", "shards": True}], [{"run": "", "shards": 2}], [{"run": "steer/a", "shards": 2}] * 2):
        with pytest.raises(ConfigError):
            steer_partial.check_steer_runs(items)
    with pytest.raises(ConfigError, match="one way"):
        pipeline.run_analysis(steer_run="steer/a", shards=2, steer_runs=[{"run": "steer/b", "shards": 2}], metrics=["m"], pool_layers=0)
    with pytest.raises(ConfigError, match="shards belongs"):
        pipeline.run_analysis(steer_runs=[{"run": "steer/b", "shards": 2}], shards=2, metrics=["m"], pool_layers=0)


def test_the_experiment_files():
    from elm.common.config import load_experiment
    exp = "config/experiments/analysis_steer_partial_full2_knr.yaml"
    pipeline.check_experiment(exp)
    e = load_experiment(exp, "analysis")
    assert e["steer_run"] == "steer/2026-10-18_qwen3-32b_full2_knr" and e["grid"] == {
        "entries": ["E5"], "shards": 4, "metrics": ["info", "m", "h", "n_names"], "pool_layers": 2}
    both = "config/experiments/analysis_steer_partial_full2_knr_both.yaml"
    pipeline.check_experiment(both)
    e = load_experiment(both, "analysis")
    assert steer_partial.check_steer_runs(e["steer_runs"]) == [{"run": "steer/2026-10-18_qwen3-32b_full2_knr", "shards": 4},
                                                               {"run": "steer/2026-10-19_qwen3-32b_full2_knr_h200", "shards": 4}]
    assert "steer_run" not in e and e["grid"] == {"entries": ["E5"], "metrics": ["info", "m", "hr2", "h", "n_names"], "pool_layers": 0}
    assert e["tag"] == "steer-partial-full2_knr-both" and entry_file("E5") == "e5.csv"


# ── several steer runs in one look ───────────────────────────────────────────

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

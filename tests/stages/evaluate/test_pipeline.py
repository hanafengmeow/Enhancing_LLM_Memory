"""The evaluate stage on toy runs (elm.stages.evaluate.pipeline): the run folder with its tables, the tests (a
known effect is found, the rank among controls, helped / hurt) and the pre-registration sha256; the proxy check
against the score run the answers run continued; the checks of the experiment file and of the inputs. The
tables themselves are tested in test_tables.py."""

import json
import math

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ConfigError
from elm.common.files import sha256_file
from elm.stages.evaluate import pipeline
from elm.stages.evaluate.results import (BIN_COLUMNS, BIN_INTERVAL_COLUMNS, BIN_INTERVALS_FILE, BINS_FILE, DIFFERENCE_COLUMNS,
                                         DIFFERENCE_FILE, GROUP_TABLE_COLUMNS, GROUP_TABLE_FILE, PAPER_TABLE_FILE, PROXY_COLUMNS,
                                         PROXY_FILE, PROXY_RULE_FILE, RESCUE_COLUMNS, RESCUES_FILE, TEST_COLUMNS, TESTS_FILE,
                                         bins_figure_name)
from elm.stages.steer.results import BASELINE


def _table(run, name: str) -> pd.DataFrame:
    """A table of an evaluate run as written (no stage reads one yet, so the stage has no loader)."""
    return pd.read_csv(run / name, dtype={"paper_id": str} if name == PAPER_TABLE_FILE else None)

GRID = {"n_permutations": 300, "n_bootstrap": 100, "n_null_teams": 3}
RULE = {"k_top": 2, "k_top_delta": 1, "min_correlation": 0.5, "delta": "d_info"}


def test_run_evaluate_writes_tables_tests_and_the_prereg_hash(toy):
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(toy.prereg),
                                run_dir=toy.dir / "eval", grid=GRID)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["prereg"]["sha256"] == sha256_file(toy.prereg) and card["n_papers"] == toy.n_steered
    assert card["upstream_runs"] == [str(toy.label.resolve()), str(toy.steer.resolve())] and card["settings"]["n_permutations"] == 300
    assert card["settings"]["ci_level"] == 0.95                                                     # base.yaml evaluate.ci_level, recorded
    groups, bins, papers, tests = (_table(out, f) for f in (GROUP_TABLE_FILE, BINS_FILE, PAPER_TABLE_FILE, TESTS_FILE))
    assert tuple(groups.columns) == GROUP_TABLE_COLUMNS and tuple(bins.columns) == BIN_COLUMNS and tuple(tests.columns) == TEST_COLUMNS
    g = groups[(groups["variant"] == "all")].set_index(["setting_id", "group"])
    assert set(groups["group"]) == {"all", "known", "recalled", "unknown", "known:strong", "known:pass", "known:R0", "known:R1",
                                    "known:full_name", "recalled:full_name", "unknown:full_name"}      # every toy first author is a full name
    assert g.loc[(toy.v.setting_id, "known:full_name"), "n"] == 8 and g.loc[(toy.v.setting_id, "known:full_name"), "info_strict"] == pytest.approx(7 / 8)
    assert g.loc[(toy.v.setting_id, "known"), "n"] == 8 and g.loc[(toy.v.setting_id, "known"), "info"] == pytest.approx(7 / 8)
    assert g.loc[(BASELINE, "known"), "info"] == 0 and g.loc[(BASELINE, "recalled"), "info"] == 1.0
    assert g.loc[(toy.minus.setting_id, "all"), "refusal_share"] == 1.0
    no_leak = groups[groups["variant"] == "no_leak"].set_index(["setting_id", "group"])
    assert no_leak.loc[(toy.v.setting_id, "unknown"), "n"] == 1                                      # p12 dropped
    assert set(bins["bin"]) == {"0-2", "257-512"} and ":" not in "".join(bins["group"])
    # the known effect: v raises info on the known papers; v beats both controls; 7 of 8 helped, none hurt; -v is tested only
    # as v's sign control (the paired difference +v minus -v), never as a setting of its own
    main = tests[(tests["comparison"] == "baseline") & (tests["variant"] == "all") & (tests["metric"] == "info")].set_index(["setting_id", "group"])
    row = main.loc[(toy.v.setting_id, "known")]
    assert row["statistic"] == pytest.approx(7 / 8) and row["p"] < 0.05 and row["n"] == 8 and row["n_blocks"] == 8
    assert row["rank"] == 0 and row["n_controls"] == 2 and row["share_helped"] == pytest.approx(7 / 8) and row["share_hurt"] == 0
    assert row["cell"] == "L4-a0.1-p1gen" and (tests["cell"] == "L4-a0.1-p1gen").all()           # the controls are of v's cell
    card_line = runs.read_run_card(out)["one_line_result"]
    assert toy.v.setting_id in card_line and "the best +v setting" in card_line and "-minus" not in card_line   # no prereg setting: the best +v
    assert row["ci_low"] <= 7 / 8 <= row["ci_high"]
    assert toy.minus.setting_id not in set(tests["setting_id"]) and main.loc[(toy.v.setting_id, "recalled"), "statistic"] == 0
    vs = tests[(tests["setting_id"] == toy.v.setting_id) & (tests["group"] == "known") & (tests["variant"] == "all") & (tests["metric"] == "info")]
    assert set(vs["comparison"]) == {"baseline", *[c.setting_id for c in toy.controls], toy.minus.setting_id}
    assert vs[vs["comparison"] != "baseline"]["rank"].isna().all() and (vs[vs["comparison"] != "baseline"]["statistic"] > 0).all()
    sign = vs[vs["comparison"] == toy.minus.setting_id].iloc[0]
    assert sign["statistic"] == pytest.approx(7 / 8) and sign["n"] == 8 and sign["p"] < 0.05           # -v refuses: info 0 everywhere
    assert set(groups[groups["kind"] == "real"]["setting_id"]) == {toy.v.setting_id, toy.minus.setting_id}   # -v stays a condition of the tables
    assert set(papers["setting_id"]) == {s["setting_id"] for s in toy.grid} and len(papers) == toy.n_steered * 5
    assert (out / "README.md").exists() and toy.v.setting_id in (out / "README.md").read_text(encoding="utf-8")
    assert not (out / PROXY_FILE).exists() and runs.read_run_card(out)["settings"]["proxy"] is None
    # STE-F5 and F15: the gain on the known papers against the gain on the unknown ones, and the pooled result with the papers behind it
    differences = _table(out, DIFFERENCE_FILE)
    assert tuple(differences.columns) == DIFFERENCE_COLUMNS and set(differences["variant"]) == {"all", "no_leak"}
    sentences = " ".join(card["result_sentences"])
    assert "gain on the known papers minus its gain on the unknown papers in info" in sentences and "over all papers -0.125" in sentences
    assert "Pooled over every paper the run steered (no oracle): info" in sentences and "0 of the label run's 0 notsure papers" in sentences
    assert card["pooled"]["runs"][str(toy.steer.resolve())]["groups"] == {"known": 8, "recalled": 2, "unknown": 2}
    assert "## Known gain minus unknown gain" in (out / "README.md").read_text(encoding="utf-8")
    assert tuple(_table(out, BIN_INTERVALS_FILE).columns) == BIN_INTERVAL_COLUMNS and tuple(_table(out, RESCUES_FILE).columns) == RESCUE_COLUMNS
    assert {p.name for p in (out / "figures").iterdir()} == {"README.md", *(bins_figure_name(m, g, toy.v.setting_id) for m, g in (("m", "known"), ("info", "known"), ("m", "recalled")))}   # figure A (detail: test_intervals.py, test_rescues.py, test_figures.py)
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "eval", grid={**GRID, "n_null_teams": 2})


def test_proxy_check_against_the_score_run(toy):
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "proxy",
                                grid={**GRID, "proxy": RULE})
    table, rule = _table(out, PROXY_FILE), json.loads((out / PROXY_RULE_FILE).read_text(encoding="utf-8"))
    assert tuple(table.columns) == PROXY_COLUMNS and table["setting_id"].tolist() == [s["setting_id"] for s in toy.grid[1:]]
    t = table.set_index("setting_id")
    assert t["s2_effect"].to_dict() == pytest.approx(toy.s2)                                   # recomputed from the shards
    assert t["s2_z_cell"].to_dict() == pytest.approx(toy.z)                                    # the score run's z within the cell
    assert t["rank"].to_dict() == {toy.v.setting_id: 1, toy.minus.setting_id: 4, toy.controls[0].setting_id: 2, toy.controls[1].setting_id: 3}
    assert t.loc[toy.v.setting_id, ["kind", "band"]].tolist() == ["real", "top"] and (t["n_papers"] == 8).all()   # the 8 known test papers only
    assert t.loc[toy.v.setting_id, "d_info"] == pytest.approx(7 / 8) and t.loc[toy.minus.setting_id, "d_info"] == pytest.approx(0.0)
    assert t.loc[toy.minus.setting_id, "d_n_names"] < 0 and t["score_run"].unique().tolist() == [str(toy.score.resolve())]
    # v leads on z, on S2 and on delta Info, -v trails: a strong positive correlation, the top condition holds
    assert rule["rule"] == {"k_top": 2, "k_top_delta": 1, "min_correlation": 0.5, "delta": "d_info"} and rule["n_settings"] == 4
    assert rule["spearman_z"]["d_info"] > 0.5 and rule["top_by_s2_z"] == [toy.v.setting_id, toy.minus.setting_id]   # real settings only
    assert rule["top_by_delta"] == [toy.v.setting_id] and rule["top_condition_z"] and rule["s2_is_selector"] and rule["top_condition_effect"]
    assert rule["reason"] == "rule" and rule["n_real"] == 2 and rule["spread"] > 0.5
    assert rule["selector"] == {"mode": "score", "metric": "margin_all"}
    assert rule["line"] == "top-2 by S2 (z within the cell) contains the top-1 by delta Info: yes; by the raw S2 effect: yes"
    card = runs.read_run_card(out)
    assert card["proxy"]["s2_is_selector"] and card["settings"]["proxy"] == rule["rule"] and "proxy:" in card["one_line_result"]
    assert card["upstream_runs"] == [str(toy.label.resolve()), str(toy.steer.resolve()), str(toy.score.resolve())]
    text = (out / "README.md").read_text(encoding="utf-8")
    assert "## Proxy check" in text and rule["line"] in text and "S2 is the selector" in text and "s2_z_cell" in text
    assert (out / PROXY_RULE_FILE).exists() and all(not (isinstance(v, float) and math.isnan(v)) for v in rule["spearman_z"].values())
    # z comes from the score run's kept settings: a score run whose kept effects are not the ones recomputed on this run's
    # known papers (other papers) is refused, and so is one that kept its settings by another metric than S2
    kept = json.loads((toy.score / "kept_settings.json").read_text(encoding="utf-8"))
    other = {**kept, "settings": [{**s, "effect": s["effect"] + 0.25} for s in kept["settings"]]}
    (toy.score / "kept_settings.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(runs.UpstreamError, match="not the score run's"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p0", grid={**GRID, "proxy": RULE})
    (toy.score / "kept_settings.json").write_text(json.dumps({**kept, "metric": "margin_pos1"}), encoding="utf-8")
    with pytest.raises(runs.UpstreamError, match="kept them by 'margin_pos1'"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p00", grid={**GRID, "proxy": RULE})
    (toy.score / "kept_settings.json").write_text(json.dumps(kept), encoding="utf-8")
    # the rule is written out (no default in code): proxy: true is refused; two steer runs are refused; an answers run
    # without a score run is refused
    with pytest.raises(ConfigError, match="write the rule out"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p1", grid={**GRID, "proxy": True})
    with pytest.raises(ConfigError, match="lacks"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p1", grid={**GRID, "proxy": {"k_top": 4}})
    with pytest.raises(ConfigError, match="exactly one steer run"):
        pipeline.run_evaluate([str(toy.steer), str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p2", grid={**GRID, "proxy": RULE})
    card = runs.read_run_card(toy.steer)
    (toy.steer / "run.json").write_text(json.dumps({**card, "settings": {k: v for k, v in card["settings"].items() if k != "from_run"}}),
                                        encoding="utf-8")
    with pytest.raises(runs.UpstreamError, match="continued none"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p3", grid={**GRID, "proxy": RULE})


def test_run_evaluate_checks_its_inputs(toy):
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.run_evaluate([str(toy.dir / "nope")], str(toy.label), split_tag="toy", run_dir=toy.dir / "e1", grid=GRID)
    empty = toy.dir / "steer_empty"
    empty.mkdir()
    (empty / "run.json").write_text(json.dumps({"run_id": "steer_empty", "model": "x", "status": "complete",
                                                "settings": runs.read_run_card(toy.steer)["settings"]}), encoding="utf-8")
    with pytest.raises(runs.UpstreamError, match="no answers.jsonl"):
        pipeline.run_evaluate([str(empty)], str(toy.label), split_tag="toy", run_dir=toy.dir / "e2", grid=GRID)
    with pytest.raises(runs.UpstreamError, match="pre-registration file"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(toy.dir / "none.md"), run_dir=toy.dir / "e3", grid=GRID)


def _add_second_setting(toy) -> str:
    """A second real +v setting in the toy steer run, answering like the baseline (effect 0); returns its id."""
    other = toy.v.setting_id.replace("c1-mean", "c2-pca")
    grid = [*toy.grid, {**toy.v.to_dict(), "setting_id": other, "method": "c2", "aggregation": "pca"}]
    (toy.steer / "grid.json").write_text(json.dumps(grid), encoding="utf-8")
    rows = [json.loads(line) for line in (toy.steer / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    rows += [{**r, "setting_id": other} for r in rows if r["setting_id"] == "baseline"]
    (toy.steer / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return other


def test_the_tune_evaluation_refuses_a_todo_and_heads_with_a_named_setting(toy):
    """The committed template (every placeholder TODO) stops the evaluation before any table is computed; on a
    tune run a filled file names the headline setting, even when another +v setting has a larger effect."""
    template = toy.dir / "prereg_template.md"
    template.write_text("# prereg\n\n- Setting id: `TODO`\n- Test rule: TODO\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="2 TODO placeholders"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(template), run_dir=toy.dir / "e4", grid=GRID)
    assert not (toy.dir / "e4").exists()
    # the other +v setting of the grid: a second real vector with a smaller effect, named by the prereg
    other = _add_second_setting(toy)
    filled = toy.dir / "prereg_filled.md"
    filled.write_text(f"# prereg\n\n- Setting id: `{other}`\n- Test rule: info on known papers, p < 0.05\n", encoding="utf-8")
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(filled), run_dir=toy.dir / "e5", grid=GRID)
    card = runs.read_run_card(out)
    assert card["prereg"]["setting_id"] == other and card["prereg"]["sha256"] == sha256_file(filled)
    assert other in card["one_line_result"] and "the pre-registered setting" in card["one_line_result"]
    assert toy.v.setting_id not in card["one_line_result"] and toy.minus.setting_id not in card["result_sentences"][1]
    assert other in (out / "README.md").read_text(encoding="utf-8") and card["settings"]["test_run"] is None
    # a tune run without a named setting: the headline is the tune ranking's best +v setting (selection on tune is allowed)
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "e6", grid=GRID)
    assert toy.v.setting_id in runs.read_run_card(out)["one_line_result"] and "the best +v setting" in runs.read_run_card(out)["one_line_result"]


def test_a_test_run_heads_with_its_one_setting_or_the_pre_registered_one(toy):
    """The test rule (docs/experiment_design.md step 7, user 2026-10-22; code.md: a refusal in code). A steer run that
    steered papers of the split's test part heads with the one real +v setting it answered, no file needed; one that
    answered two is refused unless a filled file names one of them, then that one is the headline even with the smaller
    effect (the largest effect on test is selection on test); -v is never a tested setting. One test run per evaluation."""
    toy.use_split("toy_test", toy.split_df.assign(part=toy.split_df["part"].replace({"tune": "test"})))
    def run(prereg, name, steer=None):
        return pipeline.run_evaluate(steer or [str(toy.steer)], str(toy.label), split_tag="toy_test", prereg=prereg,
                                     run_dir=toy.dir / name, grid=GRID)
    card = runs.read_run_card(run(None, "t0"))                              # v alone: the headline, no file
    assert card["settings"]["test_run"] == str(toy.steer.resolve()) and "prereg" not in card and f"{toy.v.setting_id} (the test run's one setting in the test run" in card["one_line_result"]
    other = _add_second_setting(toy)                      # effect 0, while v gains 7/8 on the known papers
    with pytest.raises(ConfigError, match="answered 2 real \\+v settings"):
        run(None, "t1")
    with pytest.raises(ConfigError, match="names no setting"):
        run(str(toy.prereg), "t2")                                              # filled, but no "Setting id:" line
    unknown = toy.dir / "prereg_unknown.md"
    unknown.write_text(f"- Setting id: `{toy.minus.setting_id}`\n- Test rule: info\n", encoding="utf-8")   # -v is never a tested setting
    with pytest.raises(ConfigError, match="did not answer as a real"):
        run(str(unknown), "t3")
    assert not any((toy.dir / n).exists() for n in ("t1", "t2", "t3"))
    filled = toy.dir / "prereg_other.md"
    filled.write_text(f"- Setting id: `{other}`\n- Test rule: info on known papers, p < 0.05\n", encoding="utf-8")
    card = runs.read_run_card(run(str(filled), "t4"))
    assert card["settings"]["test_run"] == str(toy.steer.resolve()) and card["prereg"]["setting_id"] == other
    assert f"{other} (the pre-registered setting in the test run" in card["one_line_result"] and toy.v.setting_id not in card["one_line_result"]
    # two test runs in one evaluation: refused (an evaluation reads one test run)
    import shutil
    shutil.copytree(toy.steer, toy.dir / "steer_toy_2")
    with pytest.raises(ConfigError, match="one test run"):
        run(str(filled), "t5", [str(toy.steer), str(toy.dir / "steer_toy_2")])


def test_steer_runs_of_another_split_or_label_run_are_refused(toy):
    """STE-F4 (data.md: upstream runs agree with each other): every steer run read was made on the split named (its
    run.json records the split's name and the sha256 of its split.csv) and on the label run named; the score run a
    proxy answers run continued too."""
    card = runs.read_run_card(toy.steer)
    def with_settings(run, **changes):
        c = runs.read_run_card(run)
        (run / "run.json").write_text(json.dumps({**c, "settings": {**c["settings"], **changes}}), encoding="utf-8")
    for changes, msg in [({"split_tag": "v9"}, "made on split 'v9', not 'toy'"), ({"split_sha256": "0" * 64}, "now has"),
                         ({"label_run": str(toy.dir / "label_other")}, "made from label run")]:
        with_settings(toy.steer, **changes)
        with pytest.raises(runs.UpstreamError, match=msg):
            pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "c1", grid=GRID)
        (toy.steer / "run.json").write_text(json.dumps(card), encoding="utf-8")
    with_settings(toy.score, split_tag="v9")
    with pytest.raises(runs.UpstreamError, match="steer run .*score_toy was made on split 'v9'"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "c2", grid={**GRID, "proxy": RULE})
    assert not (toy.dir / "c1").exists() and not (toy.dir / "c2").exists()
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "c3", grid=GRID)   # no proxy: fine
    assert runs.read_run_card(out)["status"] == "complete"


def test_groups_come_from_the_split_and_the_outcome_from_the_rule_that_made_it(toy, monkeypatch):
    """A split made with --group-column group_tight: the vectors and steer stages read its groups, so evaluate
    must too. Under the tightened rule the toy's 'pass' known papers are uncertain (notsure: not in the split), the
    'strong' ones stay known with the tightened outcome. A paper the split leaves out because the label run
    made it notsure is reported as `notsure` (here the toy steer run answered them: the pooled result names them)."""
    import pandas as pd
    from elm.stages.label.results import LABELS_FILE
    labels = pd.read_csv(toy.label / LABELS_FILE, dtype={"paper_id": str})
    tight = {"strong": "strong", "pass": "uncertain", "fail": "fail"}
    labels["mc_team_outcome_tight"] = labels["mc_team_outcome"].map(tight)
    labels["group_tight"] = [("notsure" if o == "pass" else g) if g == "known" else g
                             for g, o in zip(labels["group"], labels["mc_team_outcome"])]
    labels.to_csv(toy.label / LABELS_FILE, index=False)
    by_id = labels.set_index("paper_id")
    split_tight = toy.split_df.assign(group=toy.split_df["paper_id"].map(by_id["group_tight"]))
    split_tight = split_tight[split_tight["group"] != "notsure"].reset_index(drop=True)
    card = {"name": "toy_tight", "group_column": "group_tight", "label_run": str(toy.label)}
    toy.use_split("toy_tight", split_tight, card)
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy_tight", run_dir=toy.dir / "eval_tight", grid=GRID)
    assert runs.read_run_card(out)["settings"]["group_column"] == "group_tight"
    papers = _table(out, PAPER_TABLE_FILE).drop_duplicates("paper_id").set_index("paper_id")
    in_split = dict(zip(split_tight["paper_id"], split_tight["group"]))
    for pid, row in papers.iterrows():
        assert row["group"] == in_split.get(pid, "notsure"), pid      # the split's group, never the label's; else notsure
        assert row["mc_team_outcome"] == by_id.loc[pid, "mc_team_outcome_tight"]
    assert papers.loc["p03", ["mc_team_outcome", "group"]].tolist() == ["uncertain", "notsure"]   # a plain known paper, tight: notsure
    pooled = runs.read_run_card(out)["pooled"]
    assert pooled["n_notsure_label_run"] == 5 and pooled["runs"][str(toy.steer.resolve())]["n_notsure_steered"] == 4   # p01: build
    g = _table(out, GROUP_TABLE_FILE)
    g = g[(g["variant"] == "all") & (g["setting_id"] == toy.v.setting_id)].set_index("group")
    assert g.loc["known", "n"] == 4 and g.loc["known:strong", "n"] == 4 and "known:pass" not in g.index
    assert g.loc["notsure", "n"] == 4 and g.loc["all", "n"] == 12                    # the pooled result counts them
    # a split made from another label run is refused: its groups describe other labels
    monkeypatch.setattr(pipeline, "require_split", lambda name, *a, **k: (split_tight, {**card, "label_run": str(toy.dir / "label_other")}))
    with pytest.raises(runs.UpstreamError, match="was made from label run"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy_tight", run_dir=toy.dir / "eval_other", grid=GRID)


def test_every_key_of_the_experiment_file_is_checked_before_anything_is_read(toy, tmp_dir):
    """CFG-C1: a misspelt key at any level (top, grid, grid.proxy) is refused before the upstream runs are read,
    instead of falling back to a default; so is a grid key the stage does not read, and a misspelt base.yaml key."""
    def exp(text):
        f = tmp_dir / "evaluate_x.yaml"
        f.write_text("stage: evaluate\nsteer_runs: [steer/x]\nlabel_run: label/x\n" + text, encoding="utf-8")
        return f
    pipeline.check_experiment(exp("grid:\n  n_bootstrap: 10\n  ci_level: 0.9\n  proxy: {k_top: 4, k_top_delta: 2, min_correlation: 0.5, delta: d_info}\n"))
    for text, where in [("papers: {limit: 3}\n", "an experiment of the evaluate stage"), ("grid: {n_bootstraps: 10}\n", "grid of"),
                        ("grid:\n  proxy: {k_top: 4, k_top_delta: 2, min_corelation: 0.5, delta: d_info}\n", "grid.proxy of"),
                        ("grid:\n  proxy: {k_top: 4, k_top_delta: 2, min_correlation: 0.5, delta: d_infos}\n", "delta must be one of")]:
        with pytest.raises(ConfigError, match=where):
            pipeline.check_experiment(exp(text))
        with pytest.raises(ConfigError, match=where):        # through the entry point, before any upstream run is read
            pipeline.run_evaluate(["steer/none"], "label/none", split_tag="toy", run_dir=toy.dir / "never", grid=GRID, experiment=exp(text))
    assert not (toy.dir / "never").exists()
    with pytest.raises(ConfigError, match="the evaluate grid"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "never", grid={"n_permutation": 10})
    settings, rule = pipeline.stats_settings({"n_bootstrap": 7})
    assert settings == {"n_permutations": 10000, "n_bootstrap": 7, "n_null_teams": 10, "ci_level": 0.95} and rule is None


def test_the_experiment_files_of_the_stage_pass_their_own_check():
    from elm.common.config import ROOT
    for f in sorted((ROOT / "config" / "experiments").glob("evaluate_*.yaml")):
        pipeline.check_experiment(f)

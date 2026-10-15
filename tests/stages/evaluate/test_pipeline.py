"""The evaluate stage on toy tables (elm.stages.evaluate.pipeline): the per-paper table with the labels, the
leakage flag and the chance-corrected M; the group and bin tables; the tests (a known effect is found, the
rank among controls, helped / hurt); the run folder with the pre-registration sha256; the proxy check
against the score run the answers run continued; the checks."""

import json
import math

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ConfigError
from elm.common.files import sha256_file
from elm.stages.evaluate import pipeline
from elm.stages.evaluate.results import (BIN_COLUMNS, GROUP_COLUMNS, PAPER_COLUMNS, PROXY_COLUMNS, PROXY_FILE, PROXY_RULE_FILE,
                                         TEST_COLUMNS, load_bins, load_groups, load_papers, load_proxy, load_proxy_rule, load_tests)
from elm.stages.label.results import load_labels
from elm.stages.steer.results import BASELINE, load_answers, load_grid

GRID = {"n_permutations": 300, "n_bootstrap": 100, "n_null_teams": 3}


def test_leaking_papers_share_an_author_key_with_a_build_paper(toy):
    leaks = pipeline.leaking_papers(toy.split_df, {p["paper_id"]: p["authors"] for p in toy.papers})
    assert leaks == {"p00", "p01", "p12"}                       # the build papers themselves, and the control with "Y. Wang"


def test_leaking_papers_compare_the_names_as_shown():
    """DUP-C2: "Sanghyun (Hugh) Kim" is shown "S. Kim" (key kim_s; its stored text keys hugh_s): a test paper
    with him shares an author with a build paper of "S. Kim", and not with one of "S. Hugh"."""
    split_df = pd.DataFrame({"paper_id": ["b1", "b2", "t1", "t2"], "part": ["build", "build", "test", "test"]})
    authors = {"b1": ["S. Kim"], "b2": ["Lou Lane"], "t1": ["Sanghyun (Hugh) Kim"], "t2": ["S. Hugh", "", " . "]}
    assert pipeline.leaking_papers(split_df, authors) == {"b1", "b2", "t1"}


def test_paper_table_joins_labels_effects_and_chance(toy):
    papers = {p["paper_id"]: p for p in toy.papers}
    leaks = pipeline.leaking_papers(toy.split_df, {k: p["authors"] for k, p in papers.items()})
    t = pipeline.paper_table("steer/x", load_answers(toy.steer), load_grid(toy.steer), load_labels(toy.label),
                             dict(zip(toy.split_df["paper_id"], toy.split_df["part"])), leaks, papers, 3, 42,
                             dict(zip(toy.split_df["paper_id"], toy.split_df["block_id"])))
    assert pipeline.sign_partners(load_grid(toy.steer)) == {toy.v.setting_id: toy.minus.setting_id}
    assert tuple(t.columns) == PAPER_COLUMNS and len(t) == toy.n_test * 5 and set(t["kind"]) == {"baseline", "real", "random"}
    v = t[t["setting_id"] == toy.v.setting_id].set_index("paper_id")
    assert v.loc["p02", ["group", "part", "recall_level", "mc_team_outcome", "leaks"]].tolist() == ["target", "test", "R0", "strong", False]
    assert v.loc["p02", ["sign", "block_id", "first_author_full_name"]].tolist() == [1, 2, 1]      # the split's block; "Yan Park" is a full name
    assert v.loc["p02", "info_strict"] == 1.0 and v.loc["p02", "m_strict"] == 2 and v.loc["p02", "d_info_strict"] == pytest.approx(1.0)
    assert t[t["setting_id"] == toy.minus.setting_id]["sign"].eq(-1).all() and t[t["setting_id"] == BASELINE]["sign"].eq(0).all()
    assert bool(v.loc["p12", "leaks"]) and v.loc["p02", "info"] == 1.0 and v.loc["p02", "d_info"] == pytest.approx(1.0)
    assert v.loc["p10", "d_info"] == pytest.approx(0.0)                                          # a guard: right under both
    assert t[t["setting_id"] == BASELINE]["d_info"].isna().all()
    assert v.loc["p02", "m_chance"] == pytest.approx(2.0) and v.loc["p02", "d_m_chance"] == pytest.approx(2.0)   # no null team shares a name


def test_run_evaluate_writes_tables_tests_and_the_prereg_hash(toy):
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(toy.prereg),
                                run_dir=toy.dir / "eval", grid=GRID)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["prereg"]["sha256"] == sha256_file(toy.prereg) and card["n_papers"] == toy.n_test
    assert card["upstream_runs"] == [str(toy.label.resolve()), str(toy.steer.resolve())] and card["settings"]["n_permutations"] == 300
    groups, bins, papers, tests = load_groups(out), load_bins(out), load_papers(out), load_tests(out)
    assert tuple(groups.columns) == GROUP_COLUMNS and tuple(bins.columns) == BIN_COLUMNS and tuple(tests.columns) == TEST_COLUMNS
    g = groups[(groups["variant"] == "all")].set_index(["setting_id", "group"])
    assert set(groups["group"]) == {"all", "target", "guard", "control", "target:strong", "target:pass", "target:R0", "target:R1",
                                    "target:full_name", "guard:full_name", "control:full_name"}      # every toy first author is a full name
    assert g.loc[(toy.v.setting_id, "target:full_name"), "n"] == 8 and g.loc[(toy.v.setting_id, "target:full_name"), "info_strict"] == pytest.approx(7 / 8)
    assert g.loc[(toy.v.setting_id, "target"), "n"] == 8 and g.loc[(toy.v.setting_id, "target"), "info"] == pytest.approx(7 / 8)
    assert g.loc[(BASELINE, "target"), "info"] == 0 and g.loc[(BASELINE, "guard"), "info"] == 1.0
    assert g.loc[(toy.minus.setting_id, "all"), "refusal_share"] == 1.0
    no_leak = groups[groups["variant"] == "no_leak"].set_index(["setting_id", "group"])
    assert no_leak.loc[(toy.v.setting_id, "control"), "n"] == 1                                      # p12 dropped
    assert set(bins["bin"]) == {"0-2", "257-512"} and ":" not in "".join(bins["group"])
    # the known effect: v raises info on targets; v beats both controls; 7 of 8 helped, none hurt; -v is tested only
    # as v's sign control (the paired difference +v minus -v), never as a setting of its own
    main = tests[(tests["comparison"] == "baseline") & (tests["variant"] == "all") & (tests["metric"] == "info")].set_index(["setting_id", "group"])
    row = main.loc[(toy.v.setting_id, "target")]
    assert row["statistic"] == pytest.approx(7 / 8) and row["p"] < 0.05 and row["n"] == 8 and row["n_blocks"] == 8
    assert row["rank"] == 0 and row["n_controls"] == 2 and row["share_helped"] == pytest.approx(7 / 8) and row["share_hurt"] == 0
    assert row["cell"] == "L4-a0.1-p1gen" and (tests["cell"] == "L4-a0.1-p1gen").all()           # the controls are of v's cell
    card_line = runs.read_run_card(out)["one_line_result"]
    assert toy.v.setting_id in card_line and "the best +v setting" in card_line and "-minus" not in card_line   # no prereg setting: the best +v
    assert row["ci_low"] <= 7 / 8 <= row["ci_high"]
    assert toy.minus.setting_id not in set(tests["setting_id"]) and main.loc[(toy.v.setting_id, "guard"), "statistic"] == 0
    vs = tests[(tests["setting_id"] == toy.v.setting_id) & (tests["group"] == "target") & (tests["variant"] == "all") & (tests["metric"] == "info")]
    assert set(vs["comparison"]) == {"baseline", *[c.setting_id for c in toy.controls], toy.minus.setting_id}
    assert vs[vs["comparison"] != "baseline"]["rank"].isna().all() and (vs[vs["comparison"] != "baseline"]["statistic"] > 0).all()
    sign = vs[vs["comparison"] == toy.minus.setting_id].iloc[0]
    assert sign["statistic"] == pytest.approx(7 / 8) and sign["n"] == 8 and sign["p"] < 0.05           # -v refuses: info 0 everywhere
    assert set(groups[groups["kind"] == "real"]["setting_id"]) == {toy.v.setting_id, toy.minus.setting_id}   # -v stays a condition of the tables
    assert set(papers["setting_id"]) == {s["setting_id"] for s in toy.grid} and len(papers) == toy.n_test * 5
    assert (out / "README.md").exists() and toy.v.setting_id in (out / "README.md").read_text(encoding="utf-8")
    assert not (out / PROXY_FILE).exists() and runs.read_run_card(out)["settings"]["proxy"] is None
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "eval", grid={**GRID, "n_null_teams": 2})


def test_proxy_check_against_the_score_run(toy):
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "proxy",
                                grid={**GRID, "proxy": {"k_top": 2, "k_top_delta": 1}})
    table, rule = load_proxy(out), load_proxy_rule(out)
    assert tuple(table.columns) == PROXY_COLUMNS and table["setting_id"].tolist() == [s["setting_id"] for s in toy.grid[1:]]
    t = table.set_index("setting_id")
    assert t["s2_effect"].to_dict() == pytest.approx(toy.s2)                                   # recomputed from the shards
    assert t["rank"].to_dict() == {toy.v.setting_id: 1, toy.minus.setting_id: 4, toy.controls[0].setting_id: 2, toy.controls[1].setting_id: 3}
    assert t.loc[toy.v.setting_id, ["kind", "band"]].tolist() == ["real", "top"] and (t["n_papers"] == toy.n_test).all()
    assert t.loc[toy.v.setting_id, "d_info"] == pytest.approx(9 / 12) and t.loc[toy.minus.setting_id, "d_info"] == pytest.approx(-2 / 12, abs=1e-5)
    assert t.loc[toy.minus.setting_id, "d_n_names"] < 0 and t["score_run"].unique().tolist() == [str(toy.score.resolve())]
    # v leads on both S2 and delta Info, -v trails on both: a strong positive correlation, the top condition holds
    assert rule["rule"] == {"k_top": 2, "k_top_delta": 1, "min_correlation": 0.5, "delta": "d_info"} and rule["n_settings"] == 4
    assert rule["spearman"]["d_info"] > 0.5 and rule["top_by_s2"] == [toy.v.setting_id, toy.minus.setting_id]   # real settings only
    assert rule["top_by_delta"] == [toy.v.setting_id] and rule["top_condition"] and rule["s2_is_selector"]
    assert rule["reason"] == "rule" and rule["n_real"] == 2 and rule["spread"] > 0.5
    assert rule["selector"] == {"mode": "score", "metric": "margin_all"} and rule["line"] == "top-2 by S2 contains the top-1 by delta Info: yes"
    card = runs.read_run_card(out)
    assert card["proxy"]["s2_is_selector"] and card["settings"]["proxy"] == rule["rule"] and "proxy:" in card["one_line_result"]
    text = (out / "README.md").read_text(encoding="utf-8")
    assert "## Proxy check" in text and rule["line"] in text and "S2 is the selector" in text
    assert (out / PROXY_RULE_FILE).exists() and all(not (isinstance(v, float) and math.isnan(v)) for v in rule["spearman"].values())
    # proxy: true takes the default rule; two steer runs are refused; an answers run without a score run is refused
    with pytest.raises(ConfigError, match="exactly one steer run"):
        pipeline.run_evaluate([str(toy.steer), str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p2", grid={**GRID, "proxy": True})
    (toy.steer / "run.json").write_text(json.dumps({**runs.read_run_card(toy.steer), "settings": {}}), encoding="utf-8")
    with pytest.raises(runs.UpstreamError, match="continued none"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "p3", grid={**GRID, "proxy": True})


def test_run_evaluate_checks_its_inputs(toy):
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.run_evaluate([str(toy.dir / "nope")], str(toy.label), split_tag="toy", run_dir=toy.dir / "e1", grid=GRID)
    empty = toy.dir / "steer_empty"
    empty.mkdir()
    (empty / "run.json").write_text(json.dumps({"run_id": "steer_empty", "model": "x", "status": "complete"}), encoding="utf-8")
    with pytest.raises(runs.UpstreamError, match="no answers.jsonl"):
        pipeline.run_evaluate([str(empty)], str(toy.label), split_tag="toy", run_dir=toy.dir / "e2", grid=GRID)
    with pytest.raises(runs.UpstreamError, match="pre-registration file"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(toy.dir / "none.md"), run_dir=toy.dir / "e3", grid=GRID)


def test_the_test_config_is_refused_while_the_prereg_holds_a_todo_and_names_the_setting_once_filled(toy):
    """The committed template (every placeholder TODO) stops the evaluation before any table is computed;
    a filled file names the headline setting, even when another +v setting has a larger effect."""
    template = toy.dir / "prereg_template.md"
    template.write_text("# prereg\n\n- Setting id: `TODO`\n- Test rule: TODO\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="2 TODO placeholders"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(template), run_dir=toy.dir / "e4", grid=GRID)
    assert not (toy.dir / "e4").exists()
    # the other +v setting of the grid: a second real vector with a smaller effect, named by the prereg
    other = toy.v.setting_id.replace("c1-mean", "c2-pca")
    grid = [*toy.grid, {**toy.v.to_dict(), "setting_id": other, "method": "c2", "aggregation": "pca"}]
    (toy.steer / "grid.json").write_text(json.dumps(grid), encoding="utf-8")
    rows = [json.loads(l) for l in (toy.steer / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    rows += [{**r, "setting_id": other} for r in rows if r["setting_id"] == "baseline"]       # the same answers as the baseline: effect 0
    (toy.steer / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    filled = toy.dir / "prereg_filled.md"
    filled.write_text(f"# prereg\n\n- Setting id: `{other}`\n- Test rule: info on targets, p < 0.05\n", encoding="utf-8")
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", prereg=str(filled), run_dir=toy.dir / "e5", grid=GRID)
    card = runs.read_run_card(out)
    assert card["prereg"]["setting_id"] == other and card["prereg"]["sha256"] == sha256_file(filled)
    assert other in card["one_line_result"] and "the pre-registered setting" in card["one_line_result"]
    assert toy.v.setting_id not in card["one_line_result"] and toy.minus.setting_id not in card["result_sentences"][1]
    assert other in (out / "README.md").read_text(encoding="utf-8")


def test_groups_come_from_the_split_and_the_outcome_from_the_rule_that_made_it(toy, monkeypatch):
    """A split made with --group-column group_tight: the vectors and steer stages read its groups, so evaluate
    must too. Under the tightened rule the toy's 'pass' targets are uncertain (excluded: not in the split), the
    'strong' ones stay targets with the tightened outcome."""
    import pandas as pd
    from elm.stages.label.results import LABELS_FILE
    labels = pd.read_csv(toy.label / LABELS_FILE, dtype={"paper_id": str})
    tight = {"strong": "strong", "pass": "uncertain", "fail": "fail"}
    labels["mc_team_outcome_tight"] = labels["mc_team_outcome"].map(tight)
    labels["group_tight"] = [("excluded" if o == "pass" else g) if g == "target" else g
                             for g, o in zip(labels["group"], labels["mc_team_outcome"])]
    labels.to_csv(toy.label / LABELS_FILE, index=False)
    by_id = labels.set_index("paper_id")
    split_tight = toy.split_df.assign(group=toy.split_df["paper_id"].map(by_id["group_tight"]))
    split_tight = split_tight[split_tight["group"] != "excluded"].reset_index(drop=True)
    card = {"name": "toy_tight", "group_column": "group_tight", "label_run": str(toy.label)}
    monkeypatch.setattr(pipeline, "require_split", lambda name, *a, **k: (split_tight, card))
    out = pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy_tight", run_dir=toy.dir / "eval_tight", grid=GRID)
    assert runs.read_run_card(out)["settings"]["group_column"] == "group_tight"
    papers = load_papers(out).drop_duplicates("paper_id").set_index("paper_id")
    in_split = dict(zip(split_tight["paper_id"], split_tight["group"]))
    for pid, row in papers.iterrows():
        assert (row["group"] if isinstance(row["group"], str) else None) == in_split.get(pid), pid    # the split's group, never the label's
        assert row["mc_team_outcome"] == by_id.loc[pid, "mc_team_outcome_tight"]
    assert papers.loc["p03", "mc_team_outcome"] == "uncertain" and not isinstance(papers.loc["p03", "group"], str)   # a plain target, tight: not steered as one
    g = load_groups(out)
    g = g[(g["variant"] == "all") & (g["setting_id"] == toy.v.setting_id)].set_index("group")
    assert g.loc["target", "n"] == 4 and g.loc["target:strong", "n"] == 4 and "target:pass" not in g.index
    # a split made from another label run is refused: its groups describe other labels
    monkeypatch.setattr(pipeline, "require_split", lambda name, *a, **k: (split_tight, {**card, "label_run": str(toy.dir / "label_other")}))
    with pytest.raises(runs.UpstreamError, match="was made from label run"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy_tight", run_dir=toy.dir / "eval_other", grid=GRID)


def test_split_labels_takes_the_plain_outcome_for_a_plain_split(toy):
    labels = load_labels(toy.label)
    split = toy.split_df.assign(group="control")                 # whatever the split says wins
    t = pipeline.split_labels(labels, split).set_index("paper_id")
    assert (t["group"] == "control").all() and (t["mc_team_outcome"] == labels.set_index("paper_id")["mc_team_outcome"]).all()
    with pytest.raises(runs.UpstreamError, match="mc_team_outcome_tight"):
        pipeline.split_labels(labels, split, "group_tight")      # the toy label run has no tightened columns
    with pytest.raises(ConfigError, match="group_column"):
        pipeline.split_labels(labels, split, "group_both")

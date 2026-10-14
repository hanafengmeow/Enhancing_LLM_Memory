"""The evaluate stage on toy tables (elm.stages.evaluate.pipeline): the per-paper table with the labels, the
leakage flag and the chance-corrected M; the group and bin tables; the tests (a known effect is found, the
rank among controls, helped / hurt); the run folder with the pre-registration sha256; the checks."""

import json

import pytest

from elm.common import runs
from elm.common.files import sha256_file
from elm.stages.evaluate import pipeline
from elm.stages.evaluate.results import (BIN_COLUMNS, GROUP_COLUMNS, PAPER_COLUMNS, TEST_COLUMNS, load_bins, load_groups,
                                         load_papers, load_tests)
from elm.stages.label.results import load_labels
from elm.stages.steer.results import BASELINE, load_answers, load_grid

GRID = {"n_permutations": 300, "n_bootstrap": 100, "n_null_teams": 3}


def test_leaking_papers_share_an_author_key_with_a_build_paper(toy):
    leaks = pipeline.leaking_papers(toy.split_df, {p["paper_id"]: p["authors"] for p in toy.papers})
    assert leaks == {"p00", "p01", "p12"}                       # the build papers themselves, and the control with "Y. Wang"


def test_paper_table_joins_labels_effects_and_chance(toy):
    papers = {p["paper_id"]: p for p in toy.papers}
    leaks = pipeline.leaking_papers(toy.split_df, {k: p["authors"] for k, p in papers.items()})
    t = pipeline.paper_table("steer/x", load_answers(toy.steer), load_grid(toy.steer), load_labels(toy.label),
                             dict(zip(toy.split_df["paper_id"], toy.split_df["part"])), leaks, papers, 3, 42)
    assert tuple(t.columns) == PAPER_COLUMNS and len(t) == toy.n_test * 5 and set(t["kind"]) == {"baseline", "real", "random"}
    v = t[t["setting_id"] == toy.v.setting_id].set_index("paper_id")
    assert v.loc["p02", ["group", "part", "recall_level", "mc_team_outcome", "leaks"]].tolist() == ["target", "test", "R0", "strong", False]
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
    assert set(groups["group"]) == {"all", "target", "guard", "control", "target:strong", "target:pass", "target:R0", "target:R1"}
    assert g.loc[(toy.v.setting_id, "target"), "n"] == 8 and g.loc[(toy.v.setting_id, "target"), "info"] == pytest.approx(7 / 8)
    assert g.loc[(BASELINE, "target"), "info"] == 0 and g.loc[(BASELINE, "guard"), "info"] == 1.0
    assert g.loc[(toy.minus.setting_id, "all"), "refusal_share"] == 1.0
    no_leak = groups[groups["variant"] == "no_leak"].set_index(["setting_id", "group"])
    assert no_leak.loc[(toy.v.setting_id, "control"), "n"] == 1                                      # p12 dropped
    assert set(bins["bin"]) == {"0-2", "257-512"} and ":" not in "".join(bins["group"])
    # the known effect: v raises info on targets; -v does not; v beats both controls; 7 of 8 helped, none hurt
    main = tests[(tests["comparison"] == "baseline") & (tests["variant"] == "all") & (tests["metric"] == "info")].set_index(["setting_id", "group"])
    row = main.loc[(toy.v.setting_id, "target")]
    assert row["statistic"] == pytest.approx(7 / 8) and row["p"] < 0.05 and row["n"] == 8
    assert row["rank"] == 0 and row["n_controls"] == 2 and row["share_helped"] == pytest.approx(7 / 8) and row["share_hurt"] == 0
    assert row["ci_low"] <= 7 / 8 <= row["ci_high"]
    assert main.loc[(toy.minus.setting_id, "target"), "statistic"] == pytest.approx(0.0) and main.loc[(toy.v.setting_id, "guard"), "statistic"] == 0
    vs = tests[(tests["setting_id"] == toy.v.setting_id) & (tests["group"] == "target") & (tests["variant"] == "all") & (tests["metric"] == "info")]
    assert set(vs["comparison"]) == {"baseline", *[c.setting_id for c in toy.controls]} and vs[vs["comparison"] != "baseline"]["rank"].isna().all()
    assert (vs[vs["comparison"] != "baseline"]["statistic"] > 0).all()
    assert set(papers["setting_id"]) == {s["setting_id"] for s in toy.grid} and len(papers) == toy.n_test * 5
    assert (out / "README.md").exists() and toy.v.setting_id in (out / "README.md").read_text(encoding="utf-8")
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_evaluate([str(toy.steer)], str(toy.label), split_tag="toy", run_dir=toy.dir / "eval", grid={**GRID, "n_null_teams": 2})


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

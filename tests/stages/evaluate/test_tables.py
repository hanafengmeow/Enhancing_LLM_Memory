"""The evaluate stage's tables on toy inputs (elm.stages.evaluate.tables): the leakage set, the labels a paper is
reported by, the per-paper table with the labels, the effects and the chance-corrected M, and the paired tests
over author blocks."""

import math

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ConfigError, load_config
from elm.stages.evaluate import tables
from elm.stages.evaluate.results import DIFFERENCE_COLUMNS, PAPER_TABLE_COLUMNS, TEST_COLUMNS
from elm.stages.label.results import load_labels
from elm.stages.steer.results import BASELINE, load_answers, load_grid

LEVEL = load_config()["evaluate"]["ci_level"]


def _paper_table(toy, blocks=None):
    papers = {p["paper_id"]: p for p in toy.papers}
    leaks = tables.leaking_papers(toy.split_df, {k: p["authors"] for k, p in papers.items()})
    labels = tables.split_labels(load_labels(toy.label), toy.split_df)
    return tables.paper_table("steer/x", load_answers(toy.steer), load_grid(toy.steer), labels,
                              dict(zip(toy.split_df["paper_id"], toy.split_df["part"])), leaks, papers, 3, 42,
                              blocks if blocks is not None else dict(zip(toy.split_df["paper_id"], toy.split_df["block_id"])))


def test_leaking_papers_share_an_author_key_with_a_build_paper(toy):
    leaks = tables.leaking_papers(toy.split_df, {p["paper_id"]: p["authors"] for p in toy.papers})
    assert leaks == {"p00", "p01", "p12"}                       # the build papers themselves, and the unknown paper with "Y. Wang"


def test_leaking_papers_compare_the_names_as_shown():
    """DUP-C2: "Sanghyun (Hugh) Kim" is shown "S. Kim" (key kim_s; its stored text keys hugh_s): a test paper
    with him shares an author with a build paper of "S. Kim", and not with one of "S. Hugh"."""
    split_df = pd.DataFrame({"paper_id": ["b1", "b2", "t1", "t2"], "part": ["build", "build", "test", "test"]})
    authors = {"b1": ["S. Kim"], "b2": ["Lou Lane"], "t1": ["Sanghyun (Hugh) Kim"], "t2": ["S. Hugh", "", " . "]}
    assert tables.leaking_papers(split_df, authors) == {"b1", "b2", "t1"}


def test_paper_table_joins_labels_effects_and_chance(toy):
    t = _paper_table(toy)
    assert tables.sign_partners(load_grid(toy.steer)) == {toy.v.setting_id: toy.minus.setting_id}
    assert tuple(t.columns) == PAPER_TABLE_COLUMNS and len(t) == toy.n_steered * 5 and set(t["kind"]) == {"baseline", "real", "random"}
    v = t[t["setting_id"] == toy.v.setting_id].set_index("paper_id")
    assert v.loc["p02", ["group", "part", "recall_level", "mc_team_outcome", "leaks"]].tolist() == ["known", "tune", "R0", "strong", False]
    assert v.loc["p02", ["sign", "block_id", "first_author_full_name"]].tolist() == [1, 2, 1]      # the split's block; "Yan Park" is a full name
    assert v.loc["p02", "info_strict"] == 1.0 and v.loc["p02", "m_strict"] == 2 and v.loc["p02", "d_info_strict"] == pytest.approx(1.0)
    assert t[t["setting_id"] == toy.minus.setting_id]["sign"].eq(-1).all() and t[t["setting_id"] == BASELINE]["sign"].eq(0).all()
    assert bool(v.loc["p12", "leaks"]) and v.loc["p02", "info"] == 1.0 and v.loc["p02", "d_info"] == pytest.approx(1.0)
    assert v.loc["p10", "d_info"] == pytest.approx(0.0)                                          # a recalled paper: right under both
    assert t[t["setting_id"] == BASELINE]["d_info"].isna().all()
    assert v.loc["p02", "m_chance"] == pytest.approx(2.0) and v.loc["p02", "d_m_chance"] == pytest.approx(2.0)   # no null team shares a name


def test_split_labels_takes_the_plain_outcome_for_a_plain_split(toy):
    labels = load_labels(toy.label)
    split = toy.split_df.assign(group="unknown")                 # whatever the split says wins
    t = tables.split_labels(labels, split).set_index("paper_id")
    assert (t["group"] == "unknown").all() and (t["mc_team_outcome"] == labels.set_index("paper_id")["mc_team_outcome"]).all()
    with pytest.raises(runs.UpstreamError, match="mc_team_outcome_tight"):
        tables.split_labels(labels, split, "group_tight")      # the toy label run has no tightened columns
    with pytest.raises(ConfigError, match="group_column"):
        tables.split_labels(labels, split, "group_both")


def test_tests_flip_and_resample_whole_author_blocks(toy):
    """Plan v3 section 8 (audit STE-F6): v names the true authors of 7 of the 8 known test papers. With each known paper
    its own author block the gain is clear (p < 0.05, the interval above 0); with all 8 known papers in one block
    (they would share an author key) the same answers are one unit of evidence: every sign flip gives the same
    |mean|, so p = 1, and the bootstrap has nothing to resample (the interval is the mean itself)."""
    def known_info(t):
        out = tables.tests_table(t, "all", 300, 100, 42, LEVEL, tables.sign_partners(toy.grid), tables.cells_of(toy.grid))
        assert tuple(out.columns) == TEST_COLUMNS
        return out[(out["group"] == "known") & (out["metric"] == "info") & (out["comparison"] == "baseline")].iloc[0]
    apart = known_info(_paper_table(toy))
    assert apart["statistic"] == pytest.approx(7 / 8) and apart["p"] < 0.05 and apart["n_blocks"] == 8 and apart["ci_low"] > 0
    one = {pid: (0 if g == "known" else i) for i, (pid, g) in enumerate(zip(toy.split_df["paper_id"], toy.split_df["group"]))}
    together = known_info(_paper_table(toy, one))
    assert together["statistic"] == pytest.approx(7 / 8) and together["n_blocks"] == 1 and together["p"] == 1.0
    assert together["ci_low"] == together["ci_high"] == pytest.approx(7 / 8)



def test_rank_and_shares_follow_each_metric_direction(toy):
    """Gemini audit AC-1 (2026-11-30): v names the true authors of 7 of the 8 known papers, so their HR2, H and U
    fall: that is the gain, so v ranks first among its 2 controls on them, as on Info and M, and the papers helped
    are the 7 whose HR2 fell (the old code ranked it last, rank 2, and called those 7 hurt). The number of names
    written is neither better nor worse: no rank, no shares."""
    out = tables.tests_table(_paper_table(toy), "all", 300, 100, 42, LEVEL, tables.sign_partners(toy.grid), tables.cells_of(toy.grid))
    known = out[(out["group"] == "known") & (out["comparison"] == "baseline")].set_index("metric")
    for m in ("info", "m", "hr2", "h", "u"):
        assert known.loc[m, "rank"] == 0 and known.loc[m, "n_controls"] == 2 and known.loc[m, "share_helped"] == pytest.approx(7 / 8), m
    assert known.loc["hr2", "statistic"] == pytest.approx(-7 / 8) and known.loc["hr2", "share_hurt"] == 0
    assert known.loc["h", "share_hurt"] == pytest.approx(1 / 8)                       # one paper's made-up names rose
    assert known.loc["n_names", "statistic"] == pytest.approx(1.0)
    assert all(math.isnan(known.loc["n_names", c]) for c in ("rank", "share_helped", "share_hurt"))

def test_known_minus_unknown_per_setting_overall_matched_and_per_bin(toy):
    """STE-F5 on the toy: v names the true authors of 7 of the 8 known tune papers (Info gain 7/8) and of both unknown
    papers (gain 1): its gain on the known papers does not exceed its gain on the unknown ones (-1/8), the failure
    signature of a push that names everyone's authors. Matched within bins only bin 257-512 holds both groups (3
    known, 2 unknown papers: 1 - 1 = 0); bin 0-2 holds known papers only (5, gain 4/5) and has no difference.
    no_leak drops the unknown paper that shares an
    author with a build paper."""
    t = _paper_table(toy)
    out = pd.concat([tables.difference_table(t, v, 200, 42, LEVEL, tables.cells_of(toy.grid)) for v in ("all", "no_leak")])
    assert tuple(out.columns) == DIFFERENCE_COLUMNS and set(out["setting_id"]) == {toy.v.setting_id}      # real +v only
    info = out[(out["metric"] == "info")].set_index(["variant", "bin", "bin_matched"])
    plain = info.loc[("all", "all", False)]
    assert plain["difference"] == pytest.approx(7 / 8 - 1) and plain["effect_known"] == pytest.approx(7 / 8)
    assert plain["effect_unknown"] == pytest.approx(1.0) and (plain["n_known"], plain["n_unknown"], plain["n_blocks"]) == (8, 2, 10)
    assert plain["ci_low"] <= -1 / 8 <= plain["ci_high"] and plain["cell"] == "L4-a0.1-p1gen"
    matched = info.loc[("all", "all", True)]
    assert matched["difference"] == pytest.approx(0.0) and (matched["n_known"], matched["n_unknown"]) == (3, 2)
    low, high = info.loc[("all", "0-2", False)], info.loc[("all", "257-512", False)]
    assert low["effect_known"] == pytest.approx(0.8) and math.isnan(low["difference"]) and low["n_unknown"] == 0
    assert high["difference"] == pytest.approx(0.0)
    assert list(out[(out["metric"] == "info") & (out["variant"] == "all")]["bin"]) == ["all", "all", "0-2", "257-512"]
    assert info.loc[("no_leak", "all", False), "n_unknown"] == 1                                           # p12 leaks


def test_the_pooled_result_names_its_groups_and_the_notsure_papers_it_lacks(toy):
    """STE-F15 (plan v3 section 8): the pooled "push every paper" result is the group `all`; run.json says which
    groups it holds and how many of the label run's notsure papers it lacks (none is steered while the split
    gives them no part)."""
    pooled = tables.pooled_summary(_paper_table(toy), {"p01", "p03", "p99"})
    run = pooled["runs"]["steer/x"]
    assert pooled["n_notsure_label_run"] == 3 and run["n_papers"] == 12 and run["n_notsure_steered"] == 1
    assert run["groups"] == {"known": 8, "recalled": 2, "unknown": 2}


def test_a_setting_counts_only_against_the_controls_of_its_own_method():
    """Plan v3 1.6: every random direction counts, and the label-shuffled vectors of the setting's own method only."""
    from elm.stages.evaluate.tables import controls_of
    grid = [{"setting_id": "real-c1", "kind": "real", "method": "c1"}, {"setting_id": "real-c2", "kind": "real", "method": "c2"},
            {"setting_id": "random-1", "kind": "random", "method": None},
            {"setting_id": "shuf-c1", "kind": "shuffled", "method": "c1"}, {"setting_id": "shuf-c2", "kind": "shuffled", "method": "c2"}]
    assert controls_of(grid) == {"real-c1": {"random-1", "shuf-c1"}, "real-c2": {"random-1", "shuf-c2"}}


def test_the_leakage_variant_leaves_out_the_authors_of_the_build_texts():
    """A held-out paper sharing an author with a false list's source paper (vectors' build texts) leaks too."""
    import pandas as pd

    from elm.stages.evaluate.tables import leaking_papers
    split = pd.DataFrame({"paper_id": ["b1", "t1", "t2"], "part": ["build", "test", "test"]})
    authors = {"b1": ["A. Smith"], "t1": ["B. Jones"], "t2": ["C. Lee"], "src": ["B. Jones"]}
    assert leaking_papers(split, authors) == {"b1"}
    assert leaking_papers(split, authors, text_papers={"src"}) == {"b1", "t1"}


def test_cell_controls_is_the_one_rule_behind_rank_and_the_controls_condition():
    """A setting counts against the random directions and its own method's shuffled vectors (``own``) in its own cell
    (``cells``); a setting without a cell or not listed in ``own`` counts against every control given."""
    controls = ["random-1", "random-2", "shuf-c1", "shuf-c2"]
    cells = {"real": "L4", "random-1": "L4", "random-2": "L8", "shuf-c1": "L4", "shuf-c2": "L4"}
    own = {"real": {"random-1", "random-2", "shuf-c1"}}
    assert tables.cell_controls(controls, "real", cells, own) == ["random-1", "shuf-c1"]
    assert tables.cell_controls(controls, "real", {}, own) == ["random-1", "random-2", "shuf-c1"]
    assert tables.cell_controls(controls, "other", cells, own) == controls

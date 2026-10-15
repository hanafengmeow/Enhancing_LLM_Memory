"""Paper groups and the per-bin table of an old-path filter run (elm.stages.filter.old.groups)."""

import json
import math

import pandas as pd
import pytest

from elm.authorship.papers import load_candidate_papers
from elm.common.config import ConfigError, prepared_dir
from elm.stages.filter.old.compare import compare_runs
from elm.stages.filter.old.groups import bin_table, paper_groups, verdict
from elm.stages.filter.results import BIN_COLUMNS, GROUP_COLUMNS, MC_FILE, OPEN_FILE

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


def _write_hand_made_run(out_dir):
    """Small hand-made result files, with collaborator_swap for only some papers and no control at all for one."""
    p = load_candidate_papers(limit=4)
    ids = [x["paper_id"] for x in p]

    def mc(pid, mode, c0, c1):
        return [{"paper_id": pid, "mode": mode, "shuffle": k, "correct": c} for k, c in ((0, c0), (1, c1))]

    rows = []
    rows += mc(ids[0], "random_field", 1, 1) + mc(ids[0], "no_title", 1, 0) + mc(ids[0], "collaborator_swap", 1, 1)
    rows += mc(ids[1], "random_field", 1, 1) + mc(ids[1], "no_title", 1, 1) + mc(ids[1], "collaborator_swap", 1, 0)
    rows += mc(ids[2], "random_field", 1, 0) + mc(ids[2], "no_title", 0, 0)
    rows += mc(ids[3], "random_field", 1, 1)                 # nothing else measured
    (out_dir / MC_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    opens = [{"paper_id": i, "citation_bin": "x", "generated_text": "", "m": 0, "h": 0, "u": 1,
              "hr2": 1.0, "hr4": None, "hr5": 1.0, "perfect": 0, "n_names": 0} for i in ids]
    (out_dir / OPEN_FILE).write_text("\n".join(json.dumps(r) for r in opens) + "\n", encoding="utf-8")
    return ids


def test_flags_from_hand_written_results(tmp_dir):
    """paper_groups on small hand-made result files, including collaborator_swap
    for only some papers and no control at all for one paper."""
    ids = _write_hand_made_run(tmp_dir)
    df = paper_groups(tmp_dir).set_index("paper_id")
    assert list(df.loc[ids, "knows"]) == [True, True, False, True]
    assert df.loc[ids[0], "knows_strict"] == True and df.loc[ids[1], "knows_strict"] == False   # noqa: E712
    assert df.loc[ids[2], "knows_strict"] == False and pd.isna(df.loc[ids[3], "knows_strict"])  # noqa: E712
    assert df.loc[ids[0], "knows_hard"] == True and df.loc[ids[1], "knows_hard"] == False       # noqa: E712
    assert pd.isna(df.loc[ids[2], "knows_hard"]) and pd.isna(df.loc[ids[3], "knows_hard"])
    assert list(df.loc[ids, "group_strict"]) == ["knows_but_cant_say", "does_not_know", "does_not_know", "not_measured"]
    assert list(df.loc[ids, "group"]) == ["knows_but_cant_say", "knows_but_cant_say", "does_not_know", "knows_but_cant_say"]
    assert math.isnan(df.loc[ids[3], "mc_v2_all_correct"])   # same_field_swap not run: empty, not an error

    cmp = compare_runs([tmp_dir]).iloc[0]
    assert cmp["mc_no_title_both_right_%"] == pytest.approx(100 / 3)   # 1 of the 3 papers that have it
    assert cmp["mc_collab_both_right_%"] == pytest.approx(50.0)        # 1 of 2
    assert cmp["n_kbcs_strict"] == 1 and cmp["n_knows_hard"] == 1


def test_the_groups_read_knows_rule_and_the_label_threshold(tmp_dir, monkeypatch):
    """CFG-I3/I4: base.yaml filter.knows_rule is read (the one rule applied is all_correct; another value is
    refused instead of being ignored) and cant_say uses label.recall_failure_threshold, the one HR2 threshold
    (evaluation.recall_failure_threshold is gone). Every hand-made answer has HR2 = 1: cant_say under 0.5,
    and under a threshold of 1.0 nobody fails, so the three known papers become knows_and_says."""
    from elm.stages.filter.old import groups
    ids = _write_hand_made_run(tmp_dir)
    full = groups.load_config()
    assert "recall_failure_threshold" not in full["evaluation"] and full["filter"]["knows_rule"] == groups.KNOWS_RULE
    monkeypatch.setattr(groups, "load_config", lambda: {**full, "label": {**full["label"], "recall_failure_threshold": 1.0}})
    df = paper_groups(tmp_dir).set_index("paper_id")
    assert list(df.loc[ids, "group"]) == ["knows_and_says", "knows_and_says", "does_not_know", "knows_and_says"]
    monkeypatch.setattr(groups, "load_config", lambda: {**full, "filter": {**full["filter"], "knows_rule": "majority"}})
    with pytest.raises(ConfigError, match="knows_rule is 'majority'"):
        paper_groups(tmp_dir)


def test_columns_are_the_documented_ones(tmp_dir):
    _write_hand_made_run(tmp_dir)
    df = paper_groups(tmp_dir)
    assert tuple(df.columns) == GROUP_COLUMNS
    table = bin_table(df)
    assert (table.index.name, *table.columns) == BIN_COLUMNS
    assert verdict(df, "group").startswith("4 papers: knows_but_cant_say 3 (75.0%)")

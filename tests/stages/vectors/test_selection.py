"""Which build papers a vectors run builds from (elm.stages.vectors.selection): the papers section's bins, group column
and groups, checked before any model; the refusal of a group without build papers. End to end on the tiny model:
test_pipeline_selection.py and test_reuse.py."""

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ConfigError, load_config
from elm.stages.split.results import PART_COLUMNS
from elm.stages.vectors import selection


def test_build_selection_reads_the_papers_section():
    """papers.bins and papers.group_column (the pilot's vector sources): all bins = None, a list in prepare.bins order,
    the default column ``group``; an unknown, repeated or empty bins list and another column are refused."""
    bins = list(load_config()["prepare"]["bins"])
    assert selection.build_selection(None, bins) == ("group", None)
    assert selection.build_selection({"bins": "all"}, bins) == ("group", None)
    assert selection.build_selection({"bins": ["3-4", "0-2"], "group_column": "group_tight"}, bins) == ("group_tight", ["0-2", "3-4"])
    for bad in ({"bins": ["0-2", "0-3"]}, {"bins": ["0-2", "0-2"]}, {"bins": []}, {"bins": "0-2"}):
        with pytest.raises(ConfigError, match="papers.bins"):
            selection.build_selection(bad, bins)
    with pytest.raises(ConfigError, match="papers.group_column"):
        selection.build_selection({"group_column": "group_loose"}, bins)
    with pytest.raises(ConfigError, match=r"unknown keys \['parts'\]"):
        selection.build_selection({"parts": ["build"]}, bins)


def test_build_groups_reads_the_papers_section():
    """papers.groups (docs/experiment_design.md step 4): known by default, today's names in the order of the groups, an
    old name read as today's; an empty, repeated or unknown group is refused, and so is the tightened column with any
    group but known."""
    assert selection.build_groups(None) == selection.build_groups({}) == ("known",)
    assert selection.build_groups({"groups": ["recalled", "known", "notsure"]}) == ("known", "notsure", "recalled")
    assert set(selection.NAMING_ORDER) == set(selection.GROUPS)
    assert selection.build_groups({"groups": ["target"]}) == ("known",)
    assert selection.build_groups({"groups": ["known"], "group_column": "group_tight"}) == ("known",)
    for bad in ({"groups": []}, {"groups": "known"}, {"groups": ["known", "known"]}, {"groups": ["known", "famous"]},
                {"groups": ["known", "target"]}):
        with pytest.raises(ConfigError, match="papers.groups"):
            selection.build_groups(bad)
    with pytest.raises(ConfigError, match="papers.group_column 'group_tight' selects among the known papers only"):
        selection.build_groups({"groups": ["known", "notsure"], "group_column": "group_tight"})


def test_build_papers_refuses_a_group_without_build_papers():
    split = pd.DataFrame([{"paper_id": "p1", "citation_bin": "0-2", "group": "known", "block_id": 0, "part": "build"},
                          {"paper_id": "p2", "citation_bin": "0-2", "group": "notsure", "block_id": 1, "part": "tune"}],
                         columns=list(PART_COLUMNS))
    papers = [{"paper_id": "p1", "authors": ["A. One"]}, {"paper_id": "p2", "authors": ["B. Two"]}]
    got = selection.build_papers(split, ("known",), None, papers, None, None, "group", "toy")
    assert [p["paper_id"] for p in got] == ["p1"] and got[0]["group"] == "known"
    with pytest.raises(runs.UpstreamError, match="no notsure build paper under column 'group'"):
        selection.build_papers(split, ("known", "notsure"), None, papers, None, None, "group", "toy")

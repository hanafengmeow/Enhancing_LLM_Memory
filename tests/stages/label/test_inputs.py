"""The label run's inputs (elm.stages.label.inputs): the hashes of the prepared files and the check that the gap
run's first candidate lists are the team items' options (LAB-I2); the run-level refusals are in test_pipeline.py."""

import pytest

from elm.common.files import sha256_file
from elm.common.runs import UpstreamError
from elm.stages.label import inputs
from elm.stages.prepare.results import candidates_file, load_candidates, load_mc_team, mc_team_file, papers_file

ITEMS = {"p": {"options": [["S. Wu", "J. Park"], ["A. One", "B. Two"], ["C. Three", "D. Four"], ["E. Five", "F. Six"]]},
         "q": {"options": [["Q. Solo"], ["R. One"], ["S. Two"], ["T. Three"]]}}


def test_the_hashes_are_those_of_the_prepared_files():
    h = inputs.input_hashes()
    for key, file in (("papers_sha256", papers_file()), ("mc_team_sha256", mc_team_file()), ("candidates_sha256", candidates_file())):
        assert h[key] == (sha256_file(file) if file.exists() else None)


def test_the_first_candidate_lists_must_be_the_team_options():
    """Worked example: paper p's candidates start with its true list and the question's three false lists, then
    19 - 3 more teams; paper q's second candidate is another team than the question showed: refused, naming q."""
    good = {"p": {"lists": [*ITEMS["p"]["options"], ["G. Seven", "H. Eight"]]}, "q": {"lists": [*ITEMS["q"]["options"]]},
            "r": {"lists": [["X. Only"]]}}                                   # r has no team item: counted, not refused
    assert inputs.check_candidate_lists(good, ITEMS) == {"n_compared": 2, "n_candidates_only": 1, "n_items_only": 0}
    bad = {**good, "q": {"lists": [["Q. Solo"], ["Z. Other"], ["S. Two"], ["T. Three"]]}}
    with pytest.raises(UpstreamError, match="paper q: the gap run's first 4 candidate lists are not the options"):
        inputs.check_candidate_lists(bad, ITEMS)
    swapped = {**good, "p": {"lists": [ITEMS["p"]["options"][1], ITEMS["p"]["options"][0], *ITEMS["p"]["options"][2:]]}}
    with pytest.raises(UpstreamError, match="paper p"):                     # the true list must come first
        inputs.check_candidate_lists(swapped, ITEMS)


@pytest.mark.skipif(not (candidates_file().exists() and mc_team_file().exists()), reason="data/prepared is not built")
def test_the_prepared_candidates_start_with_the_team_options():
    """The real files of data/prepared/: every paper's candidates 0-3 are its team item's options."""
    assert inputs.check_candidate_lists(load_candidates(), load_mc_team())["n_compared"] == 9108

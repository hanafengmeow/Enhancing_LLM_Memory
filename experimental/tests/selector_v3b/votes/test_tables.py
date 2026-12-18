"""Stage B2, the audit and the vote table: the stored windows are checked against the pool, the schedule and the
parser; the table is the existing parser's score per candidate, the alternate denominator kept apart."""

import copy

import pytest
from shared_core.recognition import comparative
from shared_core.recognition.schema import WINDOW_STATUSES

from experimental.selector_v3b import contract, sources
from experimental.selector_v3b.votes import synthetic, tables

SETTINGS = sources.load_config()["b2"]
SHORT, LONG, paper_row = synthetic.SHORT, synthetic.LONG, synthetic.paper_row


def window_rows(paper: dict, k: int, reply_of) -> list[dict]:
    return synthetic.window_rows(paper, k, reply_of, SETTINGS)


def picker(*order: str):
    return synthetic.picker(SETTINGS["empty_reply"], *order)


def basic():
    return synthetic.basic(SETTINGS)


def mixed_statuses(window, _shown):
    return [("Ann Lee; Bob", "length"), ("NO_MATCH", "stop"), ("", "stop"), ("Ann Lee; NO_MATCH", "stop"),
            ("Zed Zed", "stop"), ("Ann Lee; A Lee; Ann Lee", "stop")][window]


# -- the audit --------------------------------------------------------------------------------------------------------

def test_every_status_and_the_repeated_and_unmatched_fields_are_counted_apart():
    paper = paper_row("p-basic", SHORT)
    audit = tables.audit_windows(paper, window_rows(paper, 8, mixed_statuses), SETTINGS, 8)
    assert audit["statuses"] == {"valid": 0, "partial": 1, "abstain": 1, "empty": 1, "truncated": 1, "mixed": 1,
                                 "invalid": 1}
    assert list(audit["statuses"]) == list(WINDOW_STATUSES)
    assert (audit["voting_windows"], audit["repeated_fields"], audit["unmatched_fields"]) == (1, 1, 2)


def test_a_short_pool_shows_every_name_in_every_window_and_a_long_one_eight_times():
    paper, rows = basic()
    audit = tables.audit_windows(paper, rows, SETTINGS, 8)
    assert (audit["n"], audit["m"], audit["windows"]) == (6, 6, 6)
    assert audit["appearances"] == [6] * 6 and audit["position_exposures"] == [[1] * 6] * 6 and audit["balanced"]
    long = paper_row("p-many", LONG)
    audit = tables.audit_windows(long, window_rows(long, 32, picker(LONG[2])), SETTINGS, 32)
    assert (audit["n"], audit["m"], audit["windows"]) == (13, 8, 13)
    assert audit["appearances"] == [8] * 13 and audit["position_exposures"] == [[1] * 8] * 13 and audit["balanced"]


def test_a_no_match_window_is_an_exposure_of_every_name_it_shows():
    paper = paper_row("p-basic", SHORT)
    audit = tables.audit_windows(paper, window_rows(paper, 8, picker()), SETTINGS, 8)
    assert audit["statuses"]["abstain"] == 6 and audit["exposures"] == [6] * 6
    assert audit["abstain_exposures"] == [6] * 6 and audit["voting_windows"] == 0


def test_an_empty_pool_has_an_explicit_empty_audit_and_no_window():
    paper = paper_row("p-empty", [])
    audit = tables.audit_windows(paper, [], SETTINGS, 8)
    assert audit["empty_pool"] and (audit["n"], audit["m"], audit["windows"]) == (0, 0, 0)
    assert audit["statuses"] == dict.fromkeys(WINDOW_STATUSES, 0) and audit["appearances"] == []
    with pytest.raises(contract.ContractError, match="empty pool"):
        tables.audit_windows(paper, basic()[1][:1], SETTINGS, 8)


def _swap_members(rows):
    r = rows[2]
    for key in ("members", "candidate_ids", "shown"):
        r[key][0], r[key][1] = r[key][1], r[key][0]


@pytest.mark.parametrize("change, error", [
    (lambda p, rows: rows[1].update(paper_id="p-other"), "another paper"),
    (lambda p, rows: rows.pop(3), "windows"),
    (lambda p, rows: rows.append(copy.deepcopy(rows[0])), "windows"),                      # a re-run row
    (lambda p, rows: _swap_members(rows), "schedule"),
    (lambda p, rows: rows[0]["candidate_ids"].reverse(), "candidate_ids"),
    (lambda p, rows: rows[0]["shown"].reverse(), "shown"),
    (lambda p, rows: rows[0].update(picked=[99]), "picked"),
    (lambda p, rows: rows[0].update(picked=[0, 0]), "picked"),
    (lambda p, rows: rows[0].update(status="invalid"), "parse"),
    (lambda p, rows: rows[0].update(unmatched=["Zed"]), "parse"),
    (lambda p, rows: rows[0].update(repeats=["Ann Lee"]), "parse"),
    (lambda p, rows: rows[0].update(finish_reason="eos"), "finish"),
    (lambda p, rows: p.update(n_candidates=7), "pool"),
    (lambda p, rows: p["texts"].__setitem__(1, "Ann Lee"), "pool"),
    (lambda p, rows: p.update(empty_pool=True), "pool"),
])
def test_rows_that_are_not_the_papers_scheduled_parsed_windows_are_refused(change, error):
    paper, rows = basic()
    change(paper, rows)
    with pytest.raises(contract.ContractError, match=error):
        tables.audit_windows(paper, rows, SETTINGS, 8)


def test_windows_scheduled_for_another_k_are_refused():
    paper, rows = basic()
    with pytest.raises(contract.ContractError, match="schedule"):
        tables.audit_windows(paper, rows, SETTINGS, 16)


# -- the vote table ---------------------------------------------------------------------------------------------------

def test_the_vote_table_is_the_existing_parsers_score_per_candidate():
    paper = paper_row("p-many", LONG)
    rows = window_rows(paper, 32, picker(LONG[2], LONG[7], LONG[11]))
    table = tables.vote_table(paper, rows, SETTINGS, 32)
    core = comparative.vote_scores([{k: r[k] for k in ("window", "members", "status", "picked")} for r in rows], 13, 8)
    assert [(t["candidate_id"], t["text"], t["place"]) for t in table] == [(i + 1, LONG[i], i) for i in range(13)]
    assert [(t["b_votes"], t["b_appearances"], t["b_rate"]) for t in table] == [
        (c["votes"], c["appearances"], c["score"]) for c in core]
    assert [t["b_rate"] for t in table][2] == 1.0 and sum(t["b_votes"] for t in table) == 24


def test_non_voting_windows_stay_in_the_denominator_and_the_alternate_is_kept_apart():
    paper = paper_row("p-basic", SHORT)
    table = tables.vote_table(paper, window_rows(paper, 8, mixed_statuses), SETTINGS, 8)
    ann, bob = table[0], table[1]
    assert (ann["b_votes"], ann["b_appearances"], ann["b_rate"]) == (1, 6, 1 / 6)      # the mixed window never votes
    assert (ann["alt_voting_votes"], ann["alt_voting_appearances"], ann["alt_voting_rate"]) == (1, 1, 1.0)
    assert (bob["b_rate"], bob["alt_voting_appearances"], bob["alt_voting_rate"]) == (0.0, 1, 0.0)
    assert ann["state"] == bob["state"] == contract.MEASURED                          # a measured zero for Bob Kay


def test_a_name_no_voting_window_showed_is_abstained_not_a_measured_zero():
    paper = paper_row("p-basic", SHORT)
    table = tables.vote_table(paper, window_rows(paper, 8, picker()), SETTINGS, 8)
    assert all(t["state"] == contract.ABSTAINED and t["b_rate"] == 0.0 and t["alt_voting_rate"] is None
               and t["alt_voting_appearances"] == 0 for t in table)


def test_position_picks_and_the_reply_order_rank():
    paper, rows = basic()                                   # every window: "Dee Roe; Ann Lee"
    table = {t["text"]: t for t in tables.vote_table(paper, rows, SETTINGS, 8)}
    assert table["Dee Roe"]["position_exposures"] == [1] * 6 == table["Dee Roe"]["position_picks"]
    assert table["Bob Kay"]["position_picks"] == [0] * 6
    assert (table["Dee Roe"]["pick_rank_mean"], table["Ann Lee"]["pick_rank_mean"]) == (0.0, 1.0)
    assert table["Bob Kay"]["pick_rank_mean"] is None
    assert all(sum(t["position_picks"]) == t["b_votes"] for t in table.values())


def test_the_wilson_interval_of_a_vote_rate():
    z = SETTINGS["wilson_z"]
    low, high = tables.wilson(5, 10, z)
    assert (round(low, 4), round(high, 4)) == (0.2366, 0.7634)                       # the textbook 5 of 10 at 95%
    assert tables.wilson(0, 6, z)[0] == 0.0 and tables.wilson(6, 6, z)[1] == 1.0
    paper, rows = basic()
    ann = tables.vote_table(paper, rows, SETTINGS, 8)[0]
    assert (ann["b_rate_low"], ann["b_rate_high"]) == tables.wilson(6, 6, z)
    with pytest.raises(contract.ContractError):
        tables.wilson(1, 0, z)


def test_an_empty_pool_has_an_empty_table():
    assert tables.vote_table(paper_row("p-empty", []), [], SETTINGS, 8) == []


# -- findings of the independent review (2026-12-18) --------------------------

@pytest.mark.parametrize("reply, finish, state, rate, abstain, unusable", [
    ("Zed Zed", "stop", contract.MEASURED, 1.0, 0, 0),
    ("NO_MATCH", "stop", contract.ABSTAINED, 0.0, 1, 0),
    ("Zed Zed", "length", tables.NO_VALID_REPLY, 0.0, 0, 1),               # cut at the budget
    ("Zed Q", "stop", tables.NO_VALID_REPLY, 0.0, 0, 1),                   # no exact name
    ("", "stop", tables.NO_VALID_REPLY, 0.0, 0, 1),                        # nothing written
])
def test_a_name_whose_windows_were_cut_or_unreadable_is_not_called_abstained(reply, finish, state, rate, abstain,
                                                                              unusable):
    paper = paper_row("p-one", ["Zed Zed"])
    row = tables.vote_table(paper, window_rows(paper, 8, lambda _w, _shown: (reply, finish)), SETTINGS, 8)[0]
    assert (row["state"], row["b_rate"], row["abstain_exposures"], row["unusable_exposures"]) == (
        state, rate, abstain, unusable)


def test_every_row_of_a_vote_table_carries_its_paper_its_k_and_the_model_when_given():
    paper, rows = basic()
    table = tables.vote_table(paper, rows, SETTINGS, 8, model="tiny-model")
    assert {(t["item_id"], t["k"], t["model"]) for t in table} == {("p-basic", 8, "tiny-model")}
    assert {t["model"] for t in tables.vote_table(paper, rows, SETTINGS, 8)} == {None}

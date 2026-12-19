"""PopQA as a frozen-feature transfer task: one question text (text_id) becomes a selector_v3_1 item of the task
popqa, part transfer, built from the stored merge pool, A readout, independent Greedy answer and forced-start answers.
Nothing of PopQA may be fitted; the scored question ids (qids) stay outside the item."""

import copy
import math

import numpy as np
import pytest

from experimental.selector_v3b import contract, signals, sources
from experimental.selector_v3b.interface import popqa_items
from experimental.selector_v3b.reference import v2_reference
from experimental.selector_v3b.rules import indicators

CFG = sources.load_config()
VIEW = {"split_version": "popqa_transfer_v1", "model": "tiny-model", "model_revision": "rev0", "k": 8,
        "pool_run": "merge/2026-01-01_tiny-model_starts-first8", "greedy_origin": "independent_greedy",
        "prompt_hashes": {"A": "a" * 64}, "source_hashes": {"merge": "b" * 64}}


def start(index: int, text: str, logps: list[float], rank: int | None = None) -> dict:
    """One forced-start answer as the answer step stores it: the answer's tokens, then the stop token."""
    return {"candidate": index, "start": {"rank": rank or index + 1, "logp": -0.5 * (index + 1)}, "text": text,
            "n_tokens": len(logps) - 1, "token_logps": logps, "forward_sum": sum(logps),
            "forward_mean": sum(logps) / len(logps), "finish_reason": "stop"}


def rows() -> dict:
    """The question text t1 (two scored questions): Greedy wrote "footballer"; of 8 starts, 0 and 2 wrote
    "politician" (once as "Politician"), 1 wrote "footballer", 5 wrote "actor"; the others were not usable."""
    merge = {"text_id": "t1", "n_candidates": 8, "options": [
        {"option": 0, "text": "politician", "normal": "politician", "candidates": [0, 2],
         "spellings": [["politician", 1], ["Politician", 1]]},
        {"option": 1, "text": "footballer", "normal": "footballer", "candidates": [1], "spellings": [["footballer", 1]]},
        {"option": 2, "text": "actor", "normal": "actor", "candidates": [5], "spellings": [["actor", 1]]}]}
    pool = {"text_id": "t1", "qids": ["q1", "q7"], "question": "What is the occupation of X?",
            "options": [{"option": o["option"], "text": o["text"], "normal": o["normal"]} for o in merge["options"]]}
    binary = [{"question_id": "t1", "candidate_id": i, "text": t, "l_yes": ly, "l_no": ln, "score": ly - ln,
               "label_mass": 0.99} for i, t, ly, ln in ((0, "politician", -0.1, -2.6), (1, "footballer", -1.5, -0.5),
                                                        (2, "actor", -3.0, -0.25))]
    greedy = {"text_id": "t1", "text": "footballer", "finish_reason": "stop"}
    answers = {"text_id": "t1", "candidates": [start(0, "politician", [-0.2, -0.4, -0.1]),
                                               start(1, "footballer", [-1.0, -0.2]),
                                               start(2, "Politician", [-0.6, -0.2, -0.1]),
                                               start(5, "actor", [-2.0, -1.0, -0.3, -0.1])]}
    return {"pool": pool, "merge": merge, "binary": binary, "greedy": greedy, "answers": answers}


def build(**change):
    data = {**rows(), **change}
    return popqa_items.item_from_popqa(data["pool"], data["merge"], data["binary"], data["greedy"], data["answers"],
                                       **VIEW)


def test_one_question_text_is_one_transfer_item_and_its_scored_ids_stay_outside():
    item, outside = build()
    contract.check_item(item)
    assert (item["task"], item["part"], item["item_id"], item["k"]) == ("popqa", "transfer", "t1", 8)
    assert outside == {"qids": ["q1", "q7"]} and "qids" not in item and "question" not in item
    assert [(c["candidate_id"], c["text"], c["frequency"], c["support_starts"]) for c in item["candidates"]] == [
        (0, "politician", 2, [0, 2]), (1, "footballer", 1, [1]), (2, "actor", 1, [5])]
    assert item["incumbents"] == [{"slot": 0, "text": "footballer", "candidate_id": 1}]
    assert [c["a_score"] for c in item["candidates"]] == [2.5, -1.0, -2.75]
    assert {c["a_state"] for c in item["candidates"]} == {contract.MEASURED}


def test_path_signals_are_the_papers_formulas_over_the_usable_starts():
    item, _ = build()
    pol, foot, actor = item["candidates"]
    sums = {0: -0.7, 1: -1.2, 2: -0.9, 5: -3.4}
    z = sum(math.exp(v) for v in sums.values())
    assert pol["path_prob_sum"] == pytest.approx((math.exp(-0.7) + math.exp(-0.9)) / z)
    assert foot["path_prob_sum"] == pytest.approx(math.exp(-1.2) / z)
    assert pol["path_fmean_max"] == pytest.approx(-0.7 / 3) and pol["path_fsum_max"] == pytest.approx(-0.7)
    assert (pol["start_rank_min"], pol["start_rank_mean"], pol["start_logp_max"]) == (1.0, 2.0, -0.5)
    assert (pol["cand0_present"], foot["cand0_present"]) == (1.0, 0.0)
    assert (pol["has_path"], actor["has_path"]) == (1, 1)


def test_the_span_of_a_single_answer_is_the_answers_own_tokens_without_the_stop_token():
    item, _ = build()
    pol, _, actor = item["candidates"]
    # politician: start 0 tokens -0.2, -0.4 (mean -0.3); start 2 tokens -0.6, -0.2 (mean -0.4)
    assert pol["span_logp_mean_max"] == pytest.approx(-0.3) and pol["span_logp_mean_avg"] == pytest.approx(-0.35)
    assert pol["span_logp_min_max"] == pytest.approx(-0.4) and pol["span_first_tok_logp_max"] == pytest.approx(-0.2)
    assert pol["span_len"] == 2.0 and actor["span_len"] == 3.0 and pol["span_cov_frac"] == 1.0
    assert pol["span_minus_path_fmean"] == pytest.approx(-0.3 - (-0.7 / 3))
    # a single answer has no place in a list: these two are constants by construction and are named as such
    assert (pol["first_pos_frac"], pol["rel_pos_mean"]) == (1.0, 0.0)
    assert set(popqa_items.CONSTANT_BY_CONSTRUCTION) == {"first_pos_frac", "rel_pos_mean", "span_cov_frac"}


def test_the_item_reaches_the_frozen_matrices_and_the_rules():
    item, _ = build()
    pairs = v2_reference.pairs(item, CFG["v2"]["max_challengers"], CFG["v2"]["allow_equal_frequency"])
    assert [(p["incumbent_slot"], p["candidate_id"]) for p in pairs] == [(0, 0), (0, 2)]      # as frequent or more
    xv, names, _ = v2_reference.matrix([item], [pairs], "freq_a_path_span")
    xs, _, _, used = signals.pair_matrix([item], [pairs], CFG["b1"])
    xr, rule_names, _ = indicators.pair_indicators(item, pairs, CFG["b3"], None)
    assert xv.shape == (2, 58) and np.isfinite(xv).all() and xs.shape == (2, 94) and used == [2, 5]
    row = dict(zip(names, xv[0]))
    assert (row["old_freq_frac"], row["new_freq_frac"], row["greedy_n_names"]) == (1 / 8, 2 / 8, 1.0)
    assert dict(zip(rule_names, xr[0]))["rule_rgr"] == 1.0                                    # 2 > 1 and 2.5 > -1.0


def test_a_spelling_of_an_option_is_that_option_and_an_answer_outside_the_pool_stays_unmatched():
    item, _ = build(greedy={"text_id": "t1", "text": "Politician", "finish_reason": "stop"})
    # the pool merged this spelling into option 0: the incumbent is that option under the pool's own text (the
    # contract binds an incumbent by exact pool text); what Greedy wrote is kept beside it
    assert item["incumbents"] == [{"slot": 0, "text": "politician", "candidate_id": 0}]
    assert (item["greedy_text"], item["greedy_spelling"]) == ("Politician", "Politician")
    item, _ = build(greedy={"text_id": "t1", "text": "singer", "finish_reason": "stop"})
    assert item["incumbents"] == [{"slot": 0, "text": "singer", "candidate_id": None}]
    assert v2_reference.pairs(item, 10, True) == []                                           # nothing comparable
    item, _ = build(greedy={"text_id": "t1", "text": "", "finish_reason": "stop"})
    assert item["incumbents"] == []


def test_a_missing_a_row_is_unavailable_not_zero_and_a_missing_start_is_no_path():
    data = rows()
    item, _ = build(binary=data["binary"][:2])
    actor = item["candidates"][2]
    assert (actor["a_state"], actor["a_score"], actor["a_l_yes"]) == (contract.UNAVAILABLE, None, None)
    with pytest.raises(contract.ContractError, match="needs A"):
        v2_reference.pairs(item, 10, True)
    answers = copy.deepcopy(data["answers"])
    answers["candidates"] = [c for c in answers["candidates"] if c["candidate"] != 5]
    item, _ = build(answers=answers)
    actor = item["candidates"][2]                       # its only start has no stored answer: unknown, not "no path"
    assert (actor["has_path"], actor["path_prob_sum"], actor["has_span"], actor["span_len"]) == (None, None, None, None)
    pairs = [{**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": 0, "candidate_id": 0}]
    assert v2_reference.matrix([item], [pairs], "freq_a")[0].shape == (1, 22)
    with pytest.raises(contract.ContractError, match="not exported"):
        v2_reference.matrix([item], [pairs], "freq_a_path_span")


@pytest.mark.parametrize("change, error", [
    (lambda d: d["pool"]["options"][1].update(text="goalkeeper"), "pool"),
    (lambda d: d["binary"][0].update(text="actor"), "text"),
    (lambda d: d["binary"].append(dict(d["binary"][0])), "twice"),
    (lambda d: d["binary"][0].update(question_id="t2"), "another question"),
    (lambda d: d["merge"]["options"][0].update(candidates=[0, 8]), "future start"),
    (lambda d: d["greedy"].update(text_id="t9"), "another question"),
    (lambda d: d["answers"].update(text_id="t9"), "another question"),
    (lambda d: d["binary"][0].update(score=math.nan, l_yes=math.nan), "a_score"),
    (lambda d: d["pool"].update(qids=[]), "qids"),
])
def test_rows_that_do_not_belong_together_are_refused(change, error):
    data = rows()
    change(data)
    with pytest.raises(contract.ContractError, match=error):
        popqa_items.item_from_popqa(data["pool"], data["merge"], data["binary"], data["greedy"], data["answers"],
                                    **VIEW)


def test_only_build_items_of_the_paper_task_may_be_fitted():
    item, _ = build()
    with pytest.raises(contract.ContractError, match="never fitted"):
        contract.check_trainable([item])
    from experimental.selector_v3b import adapter, fixtures
    paper = [adapter.item_from_v2_bundle(r, fixtures.split(), **fixtures.VIEW)[0] for r in fixtures.bundle_rows()]
    contract.check_trainable([i for i in paper if i["part"] == "build"])
    with pytest.raises(contract.ContractError, match="tune"):
        contract.check_trainable(paper)


# -- second independent review (2026-12-18): no silent choice among the stored rows ---------------------------

@pytest.mark.parametrize("change, error", [
    (lambda d: d["merge"]["options"][0]["spellings"].append(["footballer", 1]), "two options"),
    (lambda d: d["binary"].append({**d["binary"][0], "candidate_id": 9, "text": "ghost"}), "not in the pool"),
    (lambda d: d["answers"]["candidates"].append(dict(d["answers"]["candidates"][0])), "twice"),
    (lambda d: d["answers"]["candidates"][0].update(n_tokens=7), "n_tokens"),
])
def test_stored_rows_that_would_need_a_silent_choice_are_refused(change, error):
    data = rows()
    change(data)
    with pytest.raises(contract.ContractError, match=error):
        popqa_items.item_from_popqa(data["pool"], data["merge"], data["binary"], data["greedy"], data["answers"],
                                    **VIEW)

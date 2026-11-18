"""The value read: Codex's three-branch example (the covariance's sign depends on the policy), the endpoints on a mixed
question, and the representative-text rule for forward scores."""

import math

import pytest

from experimental.routes.value import branches, question_stats


def _rows(utilities, scores, logps):
    return [{"any_true": u, "new_true": u, "start_logp": lp, "forward_sum": s, "forward_mean": s}
            for u, s, lp in zip(utilities, scores, logps)]


def test_covariance_sign_depends_on_the_policy():
    # utilities (1, 0, 0), scores (1, 0, 10); uniform weights against p = (0.499, 0.500, 0.001)
    rows = _rows((1, 0, 0), (1, 0, 10), [math.log(x) for x in (0.499, 0.500, 0.001)])
    q = question_stats(rows, "forward_sum", "any_true", [1.0])
    assert q["mixed"] == 1 and q["cov_uniform"] < 0 < q["cov_p"]
    assert q["top"] == 0.0 and q["auc"] == 0.5


def test_ties_and_a_question_that_is_not_mixed():
    rows = _rows((1, 0, 1, 0), (2, 2, 1, 0), [-1, -2, -3, -4])
    q = question_stats(rows, "forward_sum", "any_true", [0.5, 2.0])
    assert q["top"] == 0.5                      # the two top-scored branches share the top: one of them correct
    assert q["auc"] == pytest.approx((1.5 + 1.0) / 4)
    # z of (2, 2, 1, 0): (0.905, 0.905, -0.302, -1.508). beta 0.5 takes weight off the incorrect branch scored 0 first:
    # E[V] 0.5 -> 0.5435; a large beta approaches the tied top pair (one correct, one not), 0.5 again (beta 2: 0.5192)
    assert q["tilt_uniform_0.5"] == pytest.approx(0.0435, abs=1e-3)
    assert 0 < q["tilt_uniform_2"] < q["tilt_uniform_0.5"]
    none = question_stats(_rows((0, 0), (1, 2), [-1, -2]), "forward_sum", "any_true", [1.0])
    assert none["mixed"] == 0 and "auc" not in none and none["cov_p"] == 0.0 and none["tilt_p_1"] == 0.0


def test_forward_scores_only_on_the_representative_text():
    paper = {"paper_id": "p", "gold": {"authors": ["Ada Lovelace", "Charles Babbage"]},
             "greedy_text": "Ada Lovelace", "greedy_finish": "stop"}
    start = {"text": "A", "logp": -1.0, "rank": 1}
    cands = [{"candidate": 0, "text": "Charles Babbage", "finish_reason": "stop", "start": start},
             {"candidate": 1, "text": "C. Babbage", "finish_reason": "stop", "start": {**start, "rank": 2}},
             {"candidate": 2, "text": "Ada Lovelace", "finish_reason": "stop", "start": {**start, "rank": 3}}]
    answers = [{"members": [0, 1], "text": "Charles Babbage", "forward_sum": -3.0, "forward_mean": -1.5},
               {"members": [2], "text": "Ada Lovelace", "forward_sum": -2.0, "forward_mean": -1.0}]
    rows = {r["candidate"]: r for r in branches(paper, cands, answers)}
    assert rows[0]["forward_sum"] == -3.0 and rows[1]["forward_sum"] is None and rows[2]["forward_sum"] == -2.0
    assert (rows[0]["new_true"], rows[1]["new_true"], rows[2]["new_true"]) == (1, 1, 0)
    assert rows[2]["any_true"] == 1 and rows[2]["is_greedy_text"] == 1 and rows[0]["is_greedy_text"] == 0
    with pytest.raises(ValueError):
        branches(paper, [{**cands[0], "start": None}], [{**answers[0], "members": [0]}])


def test_the_sensitivity_read_drops_the_greedy_text_branches():
    import importlib.util
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "scripts" / "routes" / "value.py"
    spec = importlib.util.spec_from_file_location("routes_value", f)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rows = [{**r, "is_greedy_text": g} for r, g in zip(_rows((0, 1, 0), (3, 2, 1), [-0.1, -2, -3]), (1, 0, 0))]
    q = script.per_question({"p": rows}, {"p": {"citation_bin": "0-2", "block_id": "b"}}, [1.0])
    by = {(r["utility"], r["score"]): r for r in q}
    assert by[("new_true", "start_logp")]["branches"] == 3 and by[("new_true", "start_logp")]["top"] == 0.0
    assert by[("new_true_non_greedy", "start_logp")]["branches"] == 2 and by[("new_true_non_greedy", "start_logp")]["top"] == 1.0

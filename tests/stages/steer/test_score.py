"""The fast score under steering (elm.stages.steer.score) on the tiny random model: the candidate texts,
the margins from per-name log p, the baseline against a plain call, alpha 0 against the baseline, and
the batching of all settings of one layer in one push."""

import math

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.questions.open import open_messages  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.scoring import CandidateScore, candidate_logprobs  # noqa: E402
from elm.stages.steer import score  # noqa: E402
from elm.stages.steer.directions import load_directions  # noqa: E402
from elm.stages.steer.results import BASELINE, SCORE_KEYS  # noqa: E402
from elm.stages.steer.settings import Setting  # noqa: E402


def test_candidate_texts_and_kinds(five_papers, candidates):
    c = candidates[five_papers[0]["paper_id"]]
    texts, kinds = score.candidate_texts(c, "X. Own")
    n_true = len(c["lists"][0])
    assert len(texts) == 20 + n_true + 1 and kinds == ["list"] * 20 + ["author_first"] * n_true + ["own"]
    assert texts[0] == "; ".join(c["lists"][0][:8]) and texts[-1] == "X. Own;" and texts[20] == c["lists"][0][0] + ";"   # the gap stage's ";" rule
    one = {"lists": [["A. One"], ["B. Two"]], "author_first": [["A. One"]]}
    assert score.candidate_texts(one, "X. Own")[0] == ["A. One", "B. Two", "A. One", "X. Own"]                   # a one-author paper: no ";"
    assert score.names_per_candidate(c, "X. Own") == [min(len(x), 8) for x in c["lists"]] + [1] * n_true + [1]
    assert score.candidate_texts(c, None)[1][-1] == "author_first"


def _cs(logps):
    """A CandidateScore with one token per name."""
    return CandidateScore(list(range(len(logps))), list(logps), [(i, i + 1) for i in range(len(logps))])


def test_margins_from_per_name_logp():
    scores = [_cs([-1.0, -2.0]), _cs([-3.0, -2.0]), _cs([-5.0, -4.0]), _cs([-1.5]), _cs([-0.5]), _cs([-0.25])]
    kinds = ["list", "list", "list", "author_first", "author_first", "own"]
    m = score.margins_of(scores, kinds, [2, 2, 2, 1, 1, 1])
    assert m["logp_true_per_position"] == [-1.0, -2.0]
    assert m["margin_pos1"] == pytest.approx(3.0) and m["margin_all"] == pytest.approx((3.0 + 1.0) / 2)
    assert m["margin_any_first"] == pytest.approx(-0.5 + 4.0) and m["own_margin"] == pytest.approx(-0.75)
    assert m["candidate_logp"] == [[-1.0, -2.0], [-3.0, -2.0], [-5.0, -4.0]] and m["author_first_logp"] == [-1.5, -0.5]
    assert m["own_logp"] == -0.25 and m["n_fallback"] == 0
    none = score.margins_of(scores[:3], ["list"] * 3, [2, 2, 2])
    assert math.isnan(none["margin_any_first"]) and math.isnan(none["own_margin"]) and none["own_logp"] is None
    assert score.margins_of([_cs([-1.0, -2.0, -9.0])], ["list"], [2])["logp_true_per_position"] == [-1.0, -2.0]   # "et al." left out


def test_score_paper_baseline_alpha_zero_and_batching(tiny_model, tokenizer, five_papers, candidates, toy):
    p = five_papers[0]
    prompt = render_chat(tokenizer, open_messages(p["title"], p["year"]))
    dirs = load_directions([str(toy.vectors)], "qwen3-0.6b", smoke=True)
    settings = [Setting("real", "c1", "mean", 0, 1, 0.5, "p1_and_generated", 1), Setting("random", "none", "none", 1, 1, 0.5, "p1_and_generated", 1),
                Setting("real", "c1", "mean", 0, 1, 0.0, "p1_and_generated", 1), Setting("real", "c1", "pca", 0, 2, 1.0, "all", 1)]
    rows = score.score_paper(tiny_model, tokenizer, prompt, p["paper_id"], candidates[p["paper_id"]], "X. Own", settings, dirs, batch_size=8)
    assert [r["setting_id"] for r in rows] == [BASELINE] + [s.setting_id for s in settings]
    assert all(tuple(r) == SCORE_KEYS for r in rows)
    texts, kinds = score.candidate_texts(candidates[p["paper_id"]], "X. Own")
    plain = candidate_logprobs(tiny_model, tokenizer, prompt, texts)
    hand = score.margins_of(plain, kinds, score.names_per_candidate(candidates[p["paper_id"]], "X. Own"))
    assert rows[0]["margin_all"] == pytest.approx(hand["margin_all"], abs=1e-5)            # the baseline is the plain call
    assert rows[0]["candidate_logp"][0] == pytest.approx(hand["candidate_logp"][0], abs=1e-5)
    assert rows[3]["margin_all"] == pytest.approx(rows[0]["margin_all"], abs=1e-5)         # alpha 0 = no hook
    assert rows[1]["margin_all"] != pytest.approx(rows[0]["margin_all"], abs=1e-4)         # a push changes the score
    assert rows[1]["batch_id"] == rows[2]["batch_id"] == rows[3]["batch_id"] == f"{p['paper_id']}:L1:p1_and_generated"
    assert rows[4]["batch_id"] == f"{p['paper_id']}:L2:all" and rows[0]["batch_id"].endswith(BASELINE)
    single = score.score_paper(tiny_model, tokenizer, prompt, p["paper_id"], candidates[p["paper_id"]], "X. Own", settings[:1], dirs,
                               batch_size=4, with_baseline=False)[0]
    assert single["logp_true_per_position"] == pytest.approx(rows[1]["logp_true_per_position"], abs=1e-4)   # batched = alone

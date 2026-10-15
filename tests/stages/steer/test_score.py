"""The fast score under steering (elm.stages.steer.score) on the tiny random model: the gap stage's candidate
texts, the margins by the label stage's rule from per-name log p, the baseline against a plain call, alpha 0
against the baseline, and the batching of all settings of one layer in one push."""

import math

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.metrics.margins import MARGIN_KEYS, margins  # noqa: E402
from elm.authorship.questions.open import open_messages  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.scoring import CandidateScore, candidate_logprobs  # noqa: E402
from elm.stages.gap.results import candidate_texts  # noqa: E402
from elm.stages.steer import score  # noqa: E402
from elm.stages.steer.results import BASELINE, SCORE_KEYS  # noqa: E402
from elm.stages.steer.settings import Setting, load_directions  # noqa: E402

REFERENCE = {"method": "c1", "aggregation": "mean"}


def _cs(logps):
    """A CandidateScore with one token per name."""
    return CandidateScore(list(range(len(logps))), list(logps), [(i, i + 1) for i in range(len(logps))])


def test_score_fields_follow_the_label_stage_rule():
    """The worked example of authorship/metrics/margins.py: true [-1, -2], false teams [-3, -4] and [-5], a true
    author alone at -0.5 (and one at -1.5), the own first name at -2 (kind list, index -1, scored first)."""
    cands = [("list", 0, "T", 2), ("list", 1, "F1", 2), ("list", 2, "F2", 1), ("list", -1, "Own;", 1),
             ("author_first", 0, "A;", 1), ("author_first", 1, "B;", 1)]
    scores = [_cs([-1.0, -2.0]), _cs([-3.0, -4.0]), _cs([-5.0, -9.0]), _cs([-2.0]), _cs([-1.5]), _cs([-0.5])]
    f = score.score_fields(scores, cands)
    assert {k: f[k] for k in MARGIN_KEYS} == margins([-1.0, -2.0], [[-3.0, -4.0], [-5.0]], [-1.5, -0.5], -2.0)
    assert (f["margin_pos1"], f["margin_all"], f["margin_any_first"], f["own_margin"]) == pytest.approx((3.0, 2.5, 3.5, 1.0))
    assert f["logp_true_per_position"] == [-1.0, -2.0] and f["candidate_logp"] == [[-1.0, -2.0], [-3.0, -4.0], [-5.0]]   # the own name is not a list
    assert f["author_first_logp"] == [-1.5, -0.5] and f["own_logp"] == -2.0 and f["n_fallback"] == 0
    alone = score.score_fields(scores[:1], cands[:1])                                    # no false team: every margin NaN
    assert all(math.isnan(alone[k]) for k in MARGIN_KEYS) and alone["own_logp"] is None


def test_score_paper_baseline_alpha_zero_and_batching(tiny_model, tokenizer, five_papers, candidates, toy):
    p = five_papers[0]
    prompt = render_chat(tokenizer, open_messages(p["title"], p["year"]))
    dirs = load_directions([str(toy.vectors)], "qwen3-0.6b", True, REFERENCE)
    settings = [Setting("real", "c1", "mean", 0, 1, 0.5, "p1_and_generated", 1), Setting("random", "none", "none", 1, 1, 0.5, "p1_and_generated", 1),
                Setting("real", "c1", "mean", 0, 1, 0.0, "p1_and_generated", 1), Setting("real", "c1", "pca", 0, 2, 1.0, "all", 1)]
    rows = score.score_paper(tiny_model, tokenizer, prompt, p["paper_id"], candidates[p["paper_id"]], "X. Own", settings, dirs, batch_size=8)
    assert [r["setting_id"] for r in rows] == [BASELINE] + [s.setting_id for s in settings]
    assert all(tuple(r) == SCORE_KEYS for r in rows)
    cands = candidate_texts(candidates[p["paper_id"]], "X. Own")                       # the gap stage's texts: the same as unsteered
    assert [c[2] for c in cands][-len(candidates[p["paper_id"]]["author_first"]) - 1] == "X. Own;"
    plain = candidate_logprobs(tiny_model, tokenizer, prompt, [c[2] for c in cands])
    hand = score.score_fields(plain, cands)
    assert rows[0]["margin_all"] == pytest.approx(hand["margin_all"], abs=1e-5)            # the baseline is the plain call
    assert rows[0]["candidate_logp"][0] == pytest.approx(hand["candidate_logp"][0], abs=1e-5) and len(rows[0]["candidate_logp"]) == 20
    assert rows[3]["margin_all"] == pytest.approx(rows[0]["margin_all"], abs=1e-5)         # alpha 0 = no hook
    assert rows[1]["margin_all"] != pytest.approx(rows[0]["margin_all"], abs=1e-4)         # a push changes the score
    assert rows[1]["batch_id"] == rows[2]["batch_id"] == rows[3]["batch_id"] == f"{p['paper_id']}:L1:p1_and_generated"
    assert rows[4]["batch_id"] == f"{p['paper_id']}:L2:all" and rows[0]["batch_id"].endswith(BASELINE)
    single = score.score_paper(tiny_model, tokenizer, prompt, p["paper_id"], candidates[p["paper_id"]], "X. Own", settings[:1], dirs,
                               batch_size=4, with_baseline=False)[0]
    assert single["logp_true_per_position"] == pytest.approx(rows[1]["logp_true_per_position"], abs=1e-4)   # batched = alone

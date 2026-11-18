"""The value read of a routes run's forced starts (evaluator side; agreed with Codex on 2026-11-17/18,
docs/discussions/codex/design/): can an answer-free score tell which forced start's greedy continuation turns out
correct, better than the start's own probability p(z)?

Per question, every forced start z is a branch with its continuation. Its utility V(q, z) is fixed before the read:
  any_true    the continuation names at least one true author (a diagnostic, not called V by itself)
  new_true    it names a true author the greedy answer does not (the recall endpoint: a recovered identity)
A branch whose continuation repeats the greedy answer has new_true = 0 by construction (usually the top start); the
column is_greedy_text marks it, so start_logp's top on new_true is read with that in mind.
Its scores: start_logp (the logged log p of the first token, the reference), and forward_sum, forward_mean (the frozen
model's log p of the completed text: lookahead, paid after the completion). A forward score belongs to the
representative text of its distinct answer only; a member branch whose text differs carries no score, and the share
of branches scored is reported.

Endpoints per question, on the branches that carry the score:
  top        the share of correct branches among the top-scored ones (ties shared), against the question's base rate
  auc        P(a correct branch scores above an incorrect one), ties counted half
  (both defined only on mixed questions: some branches correct, some not)
  cov_*      the covariance of V with the score standardised within the question, under the uniform policy over the
             branches and under p(z) renormalised on them (labelled: conditional on that support); the sign can differ
  tilt_*     E[V] under pi_beta = pi_0 exp(beta z) / Z minus E[V] under pi_0, for each beta, both policies
cov_* and tilt_* are 0 on a question that is not mixed. Inference resamples questions by author block, never branches.
"""

from __future__ import annotations

import numpy as np

from .endpoints import matched

SCORES = ("start_logp", "forward_sum", "forward_mean")
UTILITIES = ("any_true", "new_true")
POLICIES = ("uniform", "p")


def branches(paper: dict, cands: list[dict], answers: list[dict]) -> list[dict]:
    """One row per forced start of one paper's pool: utilities, scores, vocabulary rank and position kept apart."""
    gold = paper["gold"]["authors"]
    g = matched(gold, paper["greedy_text"], paper["greedy_finish"])["true"]
    by_index = {c["candidate"]: c for c in cands}
    rep = {}
    for a in answers:
        for i in a["members"]:
            if by_index[i]["text"] == a["text"]:
                rep[i] = a
    rows = []
    for c in cands:
        if c.get("start") is None:
            raise ValueError(f"{paper['paper_id']}: candidate {c['candidate']} has no forced start")
        m = matched(gold, c["text"], c["finish_reason"])["true"]
        a = rep.get(c["candidate"])
        rows.append({"paper_id": paper["paper_id"], "candidate": c["candidate"], "vocab_rank": c["start"]["rank"],
                     "start_text": c["start"]["text"], "is_greedy_text": int(c["text"].strip() == paper["greedy_text"].strip()),
                     "any_true": int(bool(m)), "new_true": int(bool(m - g)),
                     "n_true": len(m), "n_new": len(m - g), "start_logp": c["start"]["logp"],
                     "forward_sum": a["forward_sum"] if a else None, "forward_mean": a["forward_mean"] if a else None})
    return rows


def _weights(rows: list[dict], policy: str) -> np.ndarray:
    if policy == "uniform":
        return np.full(len(rows), 1 / len(rows))
    lp = np.array([r["start_logp"] for r in rows], dtype=float)
    w = np.exp(lp - lp.max())
    return w / w.sum()


def _standardised(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)


def question_stats(rows: list[dict], score: str, utility: str, betas: list[float]) -> dict:
    """The endpoints of one question for one score and utility, on its branches that carry the score."""
    el = [r for r in rows if r[score] is not None]
    out = {"branches": len(rows), "scored": len(el)}
    if not el:
        return {**out, "mixed": 0}
    u = np.array([r[utility] for r in el], dtype=float)
    s = np.array([r[score] for r in el], dtype=float)
    mixed = 0 < u.sum() < len(u)
    out.update({"mixed": int(mixed), "base": float(u.mean())})
    if mixed:
        top = s == s.max()
        pos, neg = s[u == 1], s[u == 0]
        out["top"] = float(u[top].mean())
        out["auc"] = float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                           / (len(pos) * len(neg)))
    z = _standardised(s)
    for pol in POLICIES:
        w = _weights(el, pol)
        eu = float(w @ u)
        out[f"cov_{pol}"] = float(w @ ((u - eu) * (z - w @ z))) if mixed else 0.0
        for b in betas:
            t = w * np.exp(b * (z - z.max()))
            out[f"tilt_{pol}_{b:g}"] = float((t / t.sum()) @ u - eu) if mixed else 0.0
    return out

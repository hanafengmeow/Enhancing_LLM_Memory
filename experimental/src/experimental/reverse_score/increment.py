"""Does the reverse score add held-out value beyond the forward score and the lists' lengths? (pilot 1 of the joint
recommendation of 2026-11-17, docs/discussions/codex/design/2026-11-17_codex_claude_joint_research_recommendation.md)

Input: the per-paper table of a reverse_score read run (papers.csv). Each paper is one pair, the true list (gold)
against the model's own greedy answer; every feature is written as gold minus greedy, so the task is symmetric:

    baseline   D_F, D_F_tok (forward, summed and per answer token), d_names (names of gold minus names of greedy),
               cut (minus 1 when the greedy answer was cut at the token limit, else 0), and with ``token_lengths``
               d_tokens (answer tokens of gold minus greedy, from the pairs file; Codex's review: name counts are not
               token lengths)
    + reverse  D_R, D_R_tok, specific, specific_tok

Each paper enters the fit twice, as (x, 1) and (-x, 0), so no side of the pair is "the gold column" (the symmetric
evaluation the recommendation asks for). A logistic model per feature set is fit on four of five folds of author blocks
and scores the held-out papers: a paper counts as right when x . w > 0 (half when 0), and its held-out log loss is that
of the right orientation. Features are scaled by the training folds' standard deviation (the mirrored rows have mean
0). A paper with any feature missing is left out of both models, and the count is reported. No threshold; exploratory.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from experimental.name_state.probe import fit_logistic, group_folds

BASELINE = ("D_F", "D_F_tok", "d_names", "cut")
TOKENS = ("d_tokens",)
REVERSE = ("D_R", "D_R_tok", "specific", "specific_tok")


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def features(row: dict) -> dict[str, float]:
    """The gold-minus-greedy features of one papers.csv row (d_tokens when the row carries both token counts)."""
    out = {k: _num(row.get(k)) for k in ("D_F", "D_F_tok", *REVERSE)}
    out["d_tokens"] = _num(row.get("n_tokens_gold")) - _num(row.get("n_tokens_greedy"))
    out["d_names"] = _num(row.get("n_gold_names")) - _num(row.get("n_greedy_names"))
    cut = str(row.get("cut_off", "")).strip().lower()
    out["cut"] = -1.0 if cut in ("1", "true") else 0.0
    return out


def usable(rows: list[dict], baseline: tuple[str, ...] = BASELINE) -> tuple[list[dict], int]:
    """The rows whose every feature is a finite number, and how many were left out."""
    keep = []
    for r in rows:
        f = features(r)
        if all(math.isfinite(f[k]) for k in (*baseline, *REVERSE)):
            keep.append({**r, **{f"x_{k}": f[k] for k in (*baseline, *REVERSE)}})
    return keep, len(rows) - len(keep)


def held_out(rows: list[dict], names: tuple[str, ...], folds: np.ndarray, l2: float, iters: int) -> tuple[np.ndarray, np.ndarray]:
    """``(score, log loss)`` of every paper from the fit on the other folds."""
    X = np.array([[r[f"x_{k}"] for k in names] for r in rows], dtype=float)
    score, loss = np.zeros(len(rows)), np.zeros(len(rows))
    for f in sorted(set(folds.tolist())):
        tr, te = folds != f, folds == f
        sd = X[tr].std(axis=0)
        sd[sd == 0] = 1.0
        Xtr = torch.tensor(np.vstack([X[tr], -X[tr]]) / sd, dtype=torch.float64)
        ytr = torch.tensor(np.r_[np.ones(tr.sum()), np.zeros(tr.sum())], dtype=torch.float64)
        w, _ = fit_logistic(Xtr, ytr, l2, iters)          # the mirrored rows make the intercept 0 up to rounding
        s = (torch.tensor(X[te] / sd, dtype=torch.float64) @ w).numpy()
        score[te] = s
        loss[te] = np.logaddexp(0.0, -s)                   # -log sigmoid(s): the right orientation's loss
    return score, loss


def right(score: np.ndarray) -> np.ndarray:
    return np.where(score > 0, 1.0, np.where(score == 0, 0.5, 0.0))


def compare(rows: list[dict], n_folds: int, l2: float, iters: int, seed: int,
            baseline: tuple[str, ...] = BASELINE) -> list[dict]:
    """Per paper: its fold, both models' held-out scores, rightness and log loss."""
    folds = group_folds([r["block_id"] for r in rows], n_folds, seed)
    s0, l0 = held_out(rows, baseline, folds, l2, iters)
    s1, l1 = held_out(rows, (*baseline, *REVERSE), folds, l2, iters)
    return [{"paper_id": r["paper_id"], "citation_bin": r["citation_bin"], "block_id": r["block_id"], "fold": int(folds[i]),
             "equal_names": int(r["x_d_names"] == 0),
             "score_base": s0[i], "score_rev": s1[i], "right_base": right(s0)[i], "right_rev": right(s1)[i],
             "loss_base": l0[i], "loss_rev": l1[i]} for i, r in enumerate(rows)]

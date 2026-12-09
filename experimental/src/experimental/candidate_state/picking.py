"""The read of a candidate_state run: label every stored name, score it with a probe on its state, and pick one
candidate per paper by each rule; then count the true authors each pick names.

Labels come from name_state.labels (the metric panel's matches; the true authors are used only here and for the
probe's training labels). The probe is name_state's (logistic, standardised per fold, L2, L-BFGS) under 5-fold
cross-validation over author blocks, trained on the names labelled true or made_up of the other folds, and it scores
EVERY stored segment of the held-out fold (weak, repeat or unaligned segments too): a pick may not look at labels, so a
candidate's probe score is the mean (or the maximum) over all its segments. A candidate with no segment scores -inf.

Picks per paper (one candidate each; ties go to the lower candidate number):
    greedy             candidate 0, the model's greedy answer
    logp_token         the highest forward_mean (the model's own log p per token of the candidate)
    logp_sum           the highest forward_sum
    random             one candidate drawn with the read's seed
    best               the candidate naming the most true authors (uses the true authors: the ceiling, not a method)
and per stored layer l (one probe per layer):
    probe_mean_L<l>    the highest mean probe score over the candidate's segments
    probe_max_L<l>     the highest single segment score
    shuffled_mean_L<l> the same as probe_mean_L<l> with a probe fit on labels shuffled within papers (its null)
The model's own choice (starts_choice's choose step, model_choice.csv `method_m`) is carried beside them as read from
its evaluate run. Every pick is scored by the metric panel (M: true authors named, levels 1-4; M strict: 1-3).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from shared_core.authorship.metrics.panel import panel
from shared_core.stats.paired import bootstrap_ci

from experimental.name_state.labels import MADE_UP, TRUE, author_index, label_answer
from experimental.name_state.probe import fit_logistic

BASE_PICKS = ("greedy", "logp_token", "logp_sum", "random", "best")
COMPARED = ("greedy", "logp_token", "random", "model_choice")    # each layer's probe_mean minus each, and minus its shuffled_mean


def probe_picks(layer: int) -> tuple[str, str, str]:
    """The names of one layer's picks: (probe_mean, probe_max, shuffled_mean)."""
    return f"probe_mean_L{layer}", f"probe_max_L{layer}", f"shuffled_mean_L{layer}"
BANDS = ("all", "<=32", "33-512", ">512")


def segment_table(rows: list[dict], candidates: dict[str, dict], papers: dict[str, dict]) -> list[dict]:
    """One row per stored segment: where it is, what it is, its paper's author block."""
    index, out = author_index(papers), []
    for r in rows:
        c, p = candidates[r["answer_id"]], papers[r["paper_id"]]
        labels = label_answer(p, c["text"], c["finish_reason"], [s["text"] for s in r["segments"]], index)
        for s, lab in zip(r["segments"], labels):
            out.append({"state_row": s["state_row"], "answer_id": r["answer_id"], "paper_id": r["paper_id"],
                        "candidate": c["candidate"], "segment": s["segment"], "name": s["text"], "kind": lab["kind"],
                        "level": lab["level"], "elsewhere": lab["elsewhere"], "block_id": p["block_id"]})
    return out


@torch.no_grad()
def _standardise(X: torch.Tensor, rows: torch.Tensor, mean: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return (X[rows].float() - mean) / sd


def out_of_fold_all(X: torch.Tensor, ys: list[np.ndarray], trainable: np.ndarray, folds: np.ndarray, l2: float,
                    iters: int) -> list[np.ndarray]:
    """Per labelling of ``ys``, every item's score from the probe fit on the ``trainable`` items of the other folds
    (standardised with their mean and sd). ``X`` ``[items, d]`` stays in its dtype on its device; one fold at a time is
    cast to float32."""
    outs = [np.full(X.shape[0], np.nan) for _ in ys]
    for f in np.unique(folds):
        train = torch.as_tensor(np.flatnonzero((folds != f) & trainable), device=X.device)
        held = torch.as_tensor(np.flatnonzero(folds == f), device=X.device)
        Xt = X[train].float()
        mean, sd = Xt.mean(0), Xt.std(0)
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        Xt = (Xt - mean) / sd
        Xh = _standardise(X, held, mean, sd)
        for out, y in zip(outs, ys):
            y_t = torch.as_tensor(np.asarray(y, dtype=np.float32)[train.cpu().numpy()], device=X.device)
            w, b = fit_logistic(Xt, y_t, l2, iters)
            out[held.cpu().numpy()] = (Xh @ w + b).cpu().numpy()
        del Xt, Xh
    return outs


def candidate_scores(segments: list[dict], scores: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    """``(mean, max)`` of the segment scores per answer_id."""
    by = {}
    for s, v in zip(segments, scores):
        by.setdefault(s["answer_id"], []).append(float(v))
    return {k: float(np.mean(v)) for k, v in by.items()}, {k: float(np.max(v)) for k, v in by.items()}


def _argmax(cands: list[dict], key) -> dict:
    """The candidate with the highest ``key`` (ties: the lower candidate number; NaN counts as -inf)."""
    def value(c):
        v = key(c)
        return -math.inf if v is None or (isinstance(v, float) and math.isnan(v)) else v
    return max(sorted(cands, key=lambda c: c["candidate"]), key=value)


def pick_table(candidates: list[dict], papers: dict[str, dict], choice: dict[str, dict], probe: dict[str, dict],
               seed: int) -> list[dict]:
    """One row per paper: for every pick of BASE_PICKS and of ``probe`` the candidate it chose and that candidate's M
    and strict M, and the model's own choice from ``choice`` (model_choice.csv rows by paper_id). ``probe``: pick name
    (probe_picks) -> {answer_id: score}; a candidate without a score counts as -inf."""
    by_paper = {}
    for c in candidates:
        by_paper.setdefault(c["paper_id"], []).append(c)
    rng, out = np.random.default_rng(seed), []
    for pid in sorted(by_paper):
        cands, p, ch = by_paper[pid], papers[pid], choice[pid]
        scored = {c["answer_id"]: panel(p["authors"], c["text"], c["finish_reason"]) for c in cands}
        chosen = {
            "greedy": next(c for c in cands if c["candidate"] == 0),
            "logp_token": _argmax(cands, lambda c: c["forward_mean"]),
            "logp_sum": _argmax(cands, lambda c: c["forward_sum"]),
            "random": sorted(cands, key=lambda c: c["candidate"])[int(rng.integers(len(cands)))],
            "best": _argmax(cands, lambda c: scored[c["answer_id"]]["m"]),
            **{name: _argmax(cands, lambda c, s=s: s.get(c["answer_id"], -math.inf)) for name, s in probe.items()},
        }
        row = {"paper_id": pid, "part": p["part"], "group": p["group"], "citation_bin": p["citation_bin"], "band": ch["band"],
               "block_id": p["block_id"], "n_candidates": len(cands)}
        for k, c in chosen.items():
            row[f"{k}_candidate"] = c["candidate"]
            row[f"{k}_m"] = scored[c["answer_id"]]["m"]
            row[f"{k}_m_strict"] = scored[c["answer_id"]]["m_strict"]
        row["model_choice_m"], row["model_choice_m_strict"] = float(ch["method_m"]), float(ch["method_m_strict"])
        out.append(row)
    return out


def summary_table(picks: list[dict], layers: list[int], n_boot: int, seed: int) -> list[dict]:
    """Per part (all, build, tune) x paper group (all, known) x band: true authors named per 100 papers by every pick,
    and each layer's probe_mean minus each pick of COMPARED and minus its own shuffled_mean, with a 95% interval over
    author blocks (paired by paper)."""
    names = [*BASE_PICKS, *(n for l in layers for n in probe_picks(l)), "model_choice"]
    out = []
    for part in ("all", "build", "tune"):
        for group in ("all", "known"):
            for band in BANDS:
                sel = [r for r in picks if (part == "all" or r["part"] == part) and (group == "all" or r["group"] == group)
                       and (band == "all" or r["band"] == band)]
                if not sel:
                    continue
                row = {"part": part, "group": group, "band": band, "papers": len(sel)}
                for k in names:
                    row[f"{k}_per100"] = 100 * float(np.mean([r[f"{k}_m"] for r in sel]))
                blocks = [r["block_id"] for r in sel]
                for layer in layers:
                    mean_pick, _, null_pick = probe_picks(layer)
                    for k in (*COMPARED, null_pick):
                        d = 100 * (np.array([r[f"{mean_pick}_m"] for r in sel], dtype=float) - np.array([r[f"{k}_m"] for r in sel], dtype=float))
                        low, high = bootstrap_ci(d, n_boot, seed, 0.95, blocks=blocks)
                        tag = "shuffled" if k == null_pick else k
                        row[f"L{layer}_minus_{tag}"], row[f"L{layer}_minus_{tag}_low"], row[f"L{layer}_minus_{tag}_high"] = float(d.mean()), low, high
                out.append(row)
    return out


def usable(segments: list[dict]) -> np.ndarray:
    """Which segments the probe trains on: those labelled true or made_up."""
    return np.array([s["kind"] in (TRUE, MADE_UP) for s in segments])

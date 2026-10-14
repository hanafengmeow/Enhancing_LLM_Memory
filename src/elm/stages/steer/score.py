"""The fast score (plan v3, section 5) under steering: for one paper, the open question is followed by
each candidate list written as the answer (teacher forcing, the prompt's cache shared), under every
setting of a layer at once (one row per candidate and setting), plus the unsteered baseline in the same
job. Candidates: the 20 lists of candidates.jsonl (index 0 the true list, 1-19 real teams), each true
author alone as a first name (``author_first``) and the model's own first name (``own``), all in the
shared "initial. surname" format.

Per setting the margins are read from the per-name log p: at list position k, margin_k = log p(true
author k | true authors before) - mean over the false lists of log p(their author k | their authors
before); ``margin_pos1`` = position 1, ``margin_all`` = the mean over positions (the selector),
``margin_any_first`` = the best single true author as the first name minus the false mean at position
1, ``own_margin`` = log p(true first author) - log p(the model's own first name). The per-name log p of
every candidate is stored too, so any other rule can be computed from the file.
"""

from __future__ import annotations

import math

from ...authorship.names import first_name_text, format_list, scored_names
from ...llm.scoring import CandidateScore, candidate_logprobs
from .directions import Directions
from .results import BASELINE
from .settings import Setting

LIST, AUTHOR_FIRST, OWN = "list", "author_first", "own"      # the kinds of candidate texts
TRUE_INDEX = 0


def candidate_texts(candidates: dict, own_first_name: str | None) -> tuple[list[str], list[str]]:
    """``(texts, kinds)`` of one paper's candidates.jsonl row (keys ``lists``, ``author_first``) and its own
    first name (None when the filter run stored none). A single name (``author_first``, ``own``) ends with
    ";" when the true list has more than one name (``names.first_name_text``, the gap stage's rule), so it
    scores exactly as position 1 of a list."""
    true = candidates["lists"][TRUE_INDEX]
    texts = [format_list(names) for names in candidates["lists"]]
    kinds = [LIST] * len(texts)
    for names in candidates.get("author_first") or []:
        texts.append(first_name_text(format_list(names), true))
        kinds.append(AUTHOR_FIRST)
    if own_first_name:
        texts.append(first_name_text(format_list([own_first_name]), true))
        kinds.append(OWN)
    return texts, kinds


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def margins_of(scores: list[CandidateScore], kinds: list[str], n_names: list[int]) -> dict:
    """The score row's margin fields from the candidates' per-name log p (``n_names`` = names per candidate
    before any "et al.", so the separator-bound "et al." never counts as a position)."""
    per_name = [s.name_logp()[:n] for s, n in zip(scores, n_names)]
    lists = [lp for lp, k in zip(per_name, kinds) if k == LIST]
    true, false = (lists[TRUE_INDEX], lists[TRUE_INDEX + 1:]) if lists else ([], [])
    false_mean = [_mean([f[k] for f in false if len(f) > k]) for k in range(len(true))]
    per_position = [true[k] - false_mean[k] for k in range(len(true)) if not math.isnan(false_mean[k])]
    firsts = [lp[0] for lp, k in zip(per_name, kinds) if k == AUTHOR_FIRST and lp]
    own = [lp for lp, k in zip(per_name, kinds) if k == OWN and lp]
    return {"logp_true_per_position": true,
            "margin_pos1": per_position[0] if per_position else math.nan,
            "margin_all": _mean(per_position),
            "margin_any_first": max(firsts) - false_mean[0] if firsts and false_mean and not math.isnan(false_mean[0]) else math.nan,
            "own_margin": true[0] - own[0][0] if own and true else math.nan,
            "candidate_logp": [lp for lp, k in zip(per_name, kinds) if k == LIST],
            "author_first_logp": firsts,
            "own_logp": own[0][0] if own else None,
            "n_fallback": int(sum(s.fallback for s in scores))}


def names_per_candidate(candidates: dict, own_first_name: str | None) -> list[int]:
    """How many names of each candidate text are scored (``names.scored_names``: at most LIST_CAP, a long
    list's "et al." never; the own name is one), the gap stage's rule."""
    n = [len(scored_names(names)) for names in candidates["lists"]]
    n += [len(scored_names(names)) for names in candidates.get("author_first") or []]
    if own_first_name:
        n.append(1)
    return n


def score_paper(model, tokenizer, prompt: str, paper_id: str, candidates: dict, own_first_name: str | None,
                settings: list[Setting], directions: Directions | None, batch_size: int,
                with_baseline: bool = True) -> list[dict]:
    """The score rows of one paper: the baseline (no push) and one row per setting. Settings are grouped by
    (layer, position): one group = one push with a vector per row, candidates x settings rows, the
    prompt's cache built once per group; ``batch_id`` names the group."""
    texts, kinds = candidate_texts(candidates, own_first_name)
    n_names = names_per_candidate(candidates, own_first_name)
    rows = []
    if with_baseline:
        scores = candidate_logprobs(model, tokenizer, prompt, texts, batch_size=batch_size)
        rows.append({"paper_id": paper_id, "setting_id": BASELINE, **margins_of(scores, kinds, n_names),
                     "batch_id": f"{paper_id}:{BASELINE}"})
    groups: dict[tuple, list[Setting]] = {}
    for s in settings:
        groups.setdefault((s.layer, s.position), []).append(s)
    for (layer, position), group in groups.items():
        if directions is None:
            raise ValueError("steered settings need the directions of the vectors runs")
        steer = directions.steer(group, repeats=len(texts))
        scores = candidate_logprobs(model, tokenizer, prompt, texts * len(group), steer=steer, batch_size=batch_size)
        for i, s in enumerate(group):
            part = scores[i * len(texts):(i + 1) * len(texts)]
            rows.append({"paper_id": paper_id, "setting_id": s.setting_id, **margins_of(part, kinds, n_names),
                         "batch_id": f"{paper_id}:L{layer}:{position}"})
    return rows

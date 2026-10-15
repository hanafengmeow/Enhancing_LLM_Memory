"""The fast score (plan v3, section 5) under steering: for one paper, the open question is followed by
each candidate written as the answer (teacher forcing, the prompt's cache shared), under every setting of a
layer at once (one row per candidate and setting), plus the unsteered baseline in the same job. The
candidates are the gap stage's (``gap/results.candidate_texts``, their one owner): the 20 lists of
candidates.jsonl (index 0 the true list, 1-19 real teams), the model's own first name (kind ``list``,
index -1) and each true author alone as a first name (``author_first``), all in the shared "initial.
surname" format, so the steered score and the unsteered gap run score exactly the same texts.

The margins are the label stage's rule (``authorship/metrics/margins.margins``, one formula): at list
position k, margin_k = log p(true author k | true authors before) - mean over the false lists of log
p(their author k | their authors before); ``margin_pos1`` = position 1, ``margin_all`` = the mean over
positions (the selector), ``margin_any_first`` = the best single true author as the first name minus the
false mean at position 1, ``own_margin`` = log p(true first author) - log p(the model's own first name);
every margin is NaN for a paper without false lists. The per-name log p of every candidate is stored too,
so any other rule can be computed from the file.
"""

from __future__ import annotations

from ...authorship.metrics.margins import margins
from ...llm.scoring import CandidateScore, candidate_logprobs
from ..gap.results import AUTHOR_FIRST_KIND, LIST_KIND, OWN_FIRST_CANDIDATE, TRUE_CANDIDATE, candidate_texts
from .results import BASELINE
from .settings import Directions, Setting


def score_fields(scores: list[CandidateScore], candidates: list[tuple]) -> dict:
    """The measurement fields of a score row from the candidates' per-name log p (``candidates`` = the
    ``(kind, candidate_index, text, n_scored)`` of gap/results.candidate_texts, in the same order as
    ``scores``; only the ``n_scored`` names of a candidate count, so a long list's "et al." never does)."""
    per_name = [s.name_logp()[:n] for s, (_, _, _, n) in zip(scores, candidates)]
    lists = {i: lp for lp, (kind, i, _, _) in zip(per_name, candidates) if kind == LIST_KIND}
    true = lists.get(TRUE_CANDIDATE, [])
    false = [lists[i] for i in sorted(lists) if i > TRUE_CANDIDATE]
    firsts = [lp[0] for lp, (kind, *_) in zip(per_name, candidates) if kind == AUTHOR_FIRST_KIND and lp]
    own = lists.get(OWN_FIRST_CANDIDATE)
    own_logp = own[0] if own else None
    return {"logp_true_per_position": true, **margins(true, false, firsts, own_logp),
            "candidate_logp": [lists[i] for i in sorted(lists) if i >= TRUE_CANDIDATE],
            "author_first_logp": firsts, "own_logp": own_logp, "n_fallback": int(sum(s.fallback for s in scores))}


def score_paper(model, tokenizer, prompt: str, paper_id: str, candidates: dict, own_first_name: str | None,
                settings: list[Setting], directions: Directions | None, batch_size: int,
                with_baseline: bool = True) -> list[dict]:
    """The score rows of one paper (``candidates``: its candidates.jsonl row): the baseline (no push) and one
    row per setting. Settings are grouped by (layer, position): one group = one push with a vector per row,
    candidates x settings rows, the prompt's cache built once per group; ``batch_id`` names the group."""
    cands = candidate_texts(candidates, own_first_name)
    texts = [text for _, _, text, _ in cands]
    rows = []
    if with_baseline:
        scores = candidate_logprobs(model, tokenizer, prompt, texts, batch_size=batch_size)
        rows.append({"paper_id": paper_id, "setting_id": BASELINE, **score_fields(scores, cands),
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
            rows.append({"paper_id": paper_id, "setting_id": s.setting_id, **score_fields(part, cands),
                         "batch_id": f"{paper_id}:L{layer}:{position}"})
    return rows

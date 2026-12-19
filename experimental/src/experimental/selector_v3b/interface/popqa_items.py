"""PopQA as a frozen-feature transfer task: one question text of the stored PopQA runs (method-v4, popqa/data/runs)
becomes a selector_v3_1 item of the task popqa and the part transfer, so the columns fitted on paper build rows can be
computed on it unchanged. Nothing here fits, normalises, balances or tunes on PopQA (contract.check_trainable refuses
such an item), and the scored question ids stay outside the item.

    item id      the text_id of the question text (13,068 of them); its qids (14,267 scored questions) are returned
                 apart: a pick made for the text is scored once per qid by the evaluation, not here
    candidates   the merge pool's options in pool order, the option number as the id (from 0); frequency and
                 supporting starts from the option's ``candidates`` (the starts that wrote one of its spellings)
    incumbent    the independent Greedy answer, one slot; bound to the option one of whose spellings is exactly the
                 answer, else kept unmatched (no pair: nothing comparable); an empty answer has no slot
    A            the binary readout joined by question and option id, the text compared; an option without a row is
                 unavailable (None), never 0
    path         the papers' formulas over the usable starts (those the pool assigned to an option): the softmax of
                 forward_sum, the largest and mean forward_mean, the start's rank and log probability
    span         adapted, not equivalent: a paper name is a span inside a list, a PopQA answer is the whole reply, so
                 its span is the reply's own tokens without the stop token (mean, minimum, first, count)

Three path and span signals are constants by construction on a single-answer task (CONSTANT_BY_CONSTRUCTION): the
answer is always first of one (first_pos_frac 1, rel_pos_mean 0) and every start that wrote it has its span
(span_cov_frac 1). A start the pool lists and the answer file does not hold makes its option's path and span signals
unknown (None), which the V2 reference refuses by name for the 41- and 58-column sets.

Worked example: text t1, K 8; starts 0 and 2 wrote "politician" (forward_sum -0.7 and -0.9), start 1 "footballer"
(-1.2), start 5 "actor" (-3.4); Greedy wrote "footballer". Candidates politician (frequency 2, starts [0, 2]),
footballer (1), actor (1); the incumbent is slot 0 = footballer; politician's path_prob_sum is
(e^-0.7 + e^-0.9) / (e^-0.7 + e^-1.2 + e^-0.9 + e^-3.4).
"""

from __future__ import annotations

import math

from .. import contract

TASK, PART = "popqa", "transfer"
CONSTANT_BY_CONSTRUCTION = ("first_pos_frac", "rel_pos_mean", "span_cov_frac")
PATH_NONE = dict.fromkeys(("path_prob_sum", "path_mean_prob_sum", "path_fmean_max", "path_fmean_mean",
                           "path_fsum_max", "start_rank_min", "start_rank_mean", "start_logp_max", "first_pos_frac",
                           "rel_pos_mean", "cand0_present"))
SPAN_NONE = dict.fromkeys(("span_cov_frac", "span_logp_mean_max", "span_logp_mean_avg", "span_logp_min_max",
                           "span_first_tok_logp_max", "span_minus_path_fmean", "span_len"))


def _softmax(values: dict[int, float]) -> dict[int, float]:
    top = max(values.values())
    weights = {k: math.exp(v - top) for k, v in values.items()}
    total = sum(weights.values())
    return {k: w / total for k, w in weights.items()}


def _signals(options: list[dict], answers: dict[int, dict]) -> dict[int, dict]:
    """``{option: its path and span signals}``; an option with a start that has no stored answer gets None for
    all of them (unknown)."""
    usable = sorted({s for o in options for s in o["candidates"]} & set(answers))
    p_sum = _softmax({s: float(answers[s]["forward_sum"]) for s in usable}) if usable else {}
    p_mean = _softmax({s: float(answers[s]["forward_mean"]) for s in usable}) if usable else {}
    out = {}
    for o in options:
        starts = sorted(o["candidates"])
        if not starts or any(s not in answers for s in starts):
            out[o["option"]] = {"has_path": None, **PATH_NONE, "has_span": None, **SPAN_NONE}
            continue
        rows = [answers[s] for s in starts]
        short = [s for s, r in zip(starts, rows) if int(r["n_tokens"]) > len(r["token_logps"])]
        if short:
            raise contract.ContractError(f"option {o['option']}: n_tokens of start(s) {short} exceeds the stored "
                                         "token log probabilities")
        spans = [[float(x) for x in r["token_logps"][:int(r["n_tokens"])]] for r in rows]
        fmeans = [float(r["forward_mean"]) for r in rows]
        path = {"has_path": 1, "path_prob_sum": sum(p_sum[s] for s in starts),
                "path_mean_prob_sum": sum(p_mean[s] for s in starts), "path_fmean_max": max(fmeans),
                "path_fmean_mean": sum(fmeans) / len(fmeans),
                "path_fsum_max": max(float(r["forward_sum"]) for r in rows),
                "start_rank_min": float(min(r["start"]["rank"] for r in rows)),
                "start_rank_mean": sum(r["start"]["rank"] for r in rows) / len(rows),
                "start_logp_max": max(float(r["start"]["logp"]) for r in rows),
                "first_pos_frac": 1.0, "rel_pos_mean": 0.0, "cand0_present": float(0 in starts)}
        if any(not s for s in spans):                    # a reply of no token: no span to read
            out[o["option"]] = {**path, "has_span": 0, **SPAN_NONE}
            continue
        means = [sum(s) / len(s) for s in spans]
        best = max(range(len(spans)), key=lambda i: (means[i], -i))
        out[o["option"]] = {**path, "has_span": 1, "span_cov_frac": 1.0, "span_logp_mean_max": means[best],
                            "span_logp_mean_avg": sum(means) / len(means),
                            "span_logp_min_max": max(min(s) for s in spans),
                            "span_first_tok_logp_max": max(s[0] for s in spans),
                            "span_minus_path_fmean": means[best] - max(fmeans), "span_len": float(len(spans[best]))}
    return out


def item_from_popqa(pool: dict, merge: dict, binary: list[dict], greedy: dict, answers: dict, *, split_version: str,
                    model: str, model_revision: str, k: int, pool_run: str, greedy_origin: str, prompt_hashes: dict,
                    source_hashes: dict) -> tuple[dict, dict]:
    """``(item, {"qids": the scored question ids})`` of one question text from its stored rows: the recognize pool
    row, the merge row, its binary rows, its Greedy row and its answer row (module docstring). Refused: rows of
    another question, a pool that is not the merge run's options, a binary row twice or with another text, no qid,
    and whatever contract.check_item refuses (a start of a larger K, a non-finite number)."""
    tid = pool["text_id"]
    where = f"PopQA text {tid!r}"
    others = [name for name, row in (("merge", merge), ("greedy", greedy), ("answers", answers))
              if row["text_id"] != tid]
    if others or any(r["question_id"] != tid for r in binary):
        raise contract.ContractError(f"{where}: rows of another question ({others or 'binary'})")
    if not pool.get("qids"):
        raise contract.ContractError(f"{where}: no qids (the scored questions of the text)")
    options = sorted(merge["options"], key=lambda o: o["option"])
    if [(o["option"], o["text"]) for o in pool["options"]] != [(o["option"], o["text"]) for o in options]:
        raise contract.ContractError(f"{where}: the recognize pool is not the merge run's options")
    scores: dict[int, dict] = {}
    for r in binary:
        if r["candidate_id"] in scores:
            raise contract.ContractError(f"{where}: option {r['candidate_id']} twice in the binary rows")
        scores[r["candidate_id"]] = r
    foreign = sorted(set(scores) - {o["option"] for o in options})
    if foreign:
        raise contract.ContractError(f"{where}: binary rows of option(s) {foreign}, which are not in the pool")
    by_start: dict[int, dict] = {}
    for c in answers["candidates"]:
        if int(c["candidate"]) in by_start:
            raise contract.ContractError(f"{where}: start {c['candidate']} twice in the answer row")
        if int(c["candidate"]) < k:
            by_start[int(c["candidate"])] = c
    signals = _signals(options, by_start)
    candidates, spelled = [], {}
    for o in options:
        row = scores.get(o["option"])
        if row is not None and row["text"] != o["text"]:
            raise contract.ContractError(f"{where}: binary text {row['text']!r} is not option {o['option']}'s text")
        numbers = {name: (None if row is None else float(row[field])) for name, field in
                   (("a_score", "score"), ("a_l_yes", "l_yes"), ("a_l_no", "l_no"), ("a_label_mass", "label_mass"))}
        candidates.append({"candidate_id": int(o["option"]), "text": o["text"], "frequency": len(o["candidates"]),
                           "support_starts": sorted(int(s) for s in o["candidates"]),
                           "a_state": contract.UNAVAILABLE if row is None else contract.MEASURED, **numbers,
                           **signals[o["option"]]})
        for spelling in {o["text"], *(s for s, _count in o.get("spellings", []))}:
            if spelled.setdefault(spelling, int(o["option"])) != int(o["option"]):
                raise contract.ContractError(f"{where}: the spelling {spelling!r} is claimed by two options "
                                             f"({spelled[spelling]} and {o['option']})")
    answer = (greedy.get("text") or "").strip()
    incumbents = [{"slot": 0, "text": answer, "candidate_id": None}] if answer else []
    item = {"schema": contract.SCHEMA, "task": TASK, "split_version": split_version, "model": model,
            "model_revision": model_revision, "k": int(k), "item_id": tid, "block_id": tid, "part": PART,
            "prompt_hashes": dict(prompt_hashes), "pool_run": pool_run, "greedy_origin": greedy_origin,
            "source_hashes": dict(source_hashes), "greedy_text": answer,
            "greedy_finish": greedy.get("finish_reason"), "incumbents": incumbents,
            "candidates": candidates}
    if answer in spelled:                                # one of the option's spellings, exactly
        option = next(c for c in candidates if c["candidate_id"] == spelled[answer])
        if answer != option["text"]:                     # the contract binds an incumbent by the pool's own text
            item["incumbents"] = [{"slot": 0, "text": option["text"], "candidate_id": option["candidate_id"]}]
            item["greedy_spelling"] = answer
        else:
            incumbents[0]["candidate_id"] = option["candidate_id"]
    contract.check_item(item)
    return item, {"qids": list(pool["qids"])}

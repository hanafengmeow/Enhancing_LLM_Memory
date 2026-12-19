"""Proposal builders, identical-proposal rule controls, bipartite matching, and exact L1-L4 labeling."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from shared_core.authorship.metrics.answers import read_names, score_answer

NAME_SEP = "; "


@lru_cache(maxsize=500_000)
def _cached_score(gold: tuple[str, ...], text: str, finish_reason: str) -> dict:
    return score_answer(list(gold), text, finish_reason)


def _validate_options(paper_id: str, options: list[dict]) -> dict[str, dict]:
    by_text: dict[str, dict] = {}
    for opt in options:
        text = opt["text"]
        if text in by_text:
            raise ValueError(f"paper {paper_id}: duplicate option text {text!r}")
        for key in ("score", "l_yes", "l_no", "label_mass"):
            val = float(opt[key])
            if not math.isfinite(val):
                raise ValueError(f"paper {paper_id} option {opt['option']}: non-finite {key}={val!r}")
        if int(opt["candidates"]) < 1:
            raise ValueError(f"paper {paper_id} option {opt['option']}: invalid candidates={opt['candidates']}")
        by_text[text] = opt
    return by_text


def build_paper_record(paper_id: str, greedy_text: str | None, greedy_finish: str | None,
                       options: list[dict], k: int) -> dict:
    """Build a label-free paper record preserving unmatched incumbents and exact spellings."""
    incumbents = read_names(greedy_text, greedy_finish)
    by_text = _validate_options(paper_id, options)
    ordered = sorted(options, key=lambda o: int(o["option"]))
    present_slots = [i for i, name in enumerate(incumbents) if name in by_text]
    return {
        "paper_id": paper_id, "k": int(k),
        "greedy_text": "" if greedy_text is None else greedy_text,
        "greedy_finish": greedy_finish or "stop",
        "incumbents": incumbents, "options": ordered,
        "by_text": by_text, "present_slots": present_slots,
    }


def _make_pair(rec: dict, idx: int, slot: int, old_opt: dict, new_opt: dict) -> dict:
    return {
        "paper_id": rec["paper_id"], "pair_idx": idx, "slot": slot,
        "old_opt": int(old_opt["option"]), "new_opt": int(new_opt["option"]),
        "old_text": old_opt["text"], "new_text": new_opt["text"],
        "c_old": int(old_opt["candidates"]), "c_new": int(new_opt["candidates"]),
        "a_old": float(old_opt["score"]), "a_new": float(new_opt["score"]),
        "fmean_old": float(old_opt.get("path_fmean_max", 0.0)),
        "fmean_new": float(new_opt.get("path_fmean_max", 0.0)),
        "both_have_path": bool(int(old_opt.get("has_path", 0)) and int(new_opt.get("has_path", 0))),
    }


def all_zip_pairs(rec: dict) -> list[dict]:
    """Pair present incumbents (low freq, reverse option tie) with non-incumbents (high freq, option tie)."""
    by_text, inc_set = rec["by_text"], set(rec["incumbents"])
    inc_items = sorted(
        [(slot, by_text[rec["incumbents"][slot]]) for slot in rec["present_slots"]],
        key=lambda item: (int(item[1]["candidates"]), -int(item[1]["option"])),
    )
    cand_sorted = sorted(
        [o for o in rec["options"] if o["text"] not in inc_set],
        key=lambda o: (-int(o["candidates"]), int(o["option"])),
    )
    return [_make_pair(rec, idx, slot, old_o, new_o)
            for idx, ((slot, old_o), new_o) in enumerate(zip(inc_items, cand_sorted))]


def strict_zip_pairs(rec: dict) -> list[dict]:
    """Subset of all_zip_pairs where challenger frequency strictly exceeds incumbent frequency."""
    return [p for p in all_zip_pairs(rec) if p["c_new"] > p["c_old"]]


def build_expanded_pairs(rec: dict, max_challengers: int = 10, strict_freq: bool = True) -> list[dict]:
    """V2 expanded Cartesian pairs between present incumbents and top non-incumbent challengers."""
    inc_set, by_text = set(rec["incumbents"]), rec["by_text"]
    cands = sorted(
        [o for o in rec["options"] if o["text"] not in inc_set],
        key=lambda o: (-int(o["candidates"]), -float(o.get("path_prob_sum", 0.0)), -float(o["score"]), int(o["option"])),
    )[:max_challengers]
    pairs = []
    for slot in rec["present_slots"]:
        old_opt = by_text[rec["incumbents"][slot]]
        for new_opt in cands:
            if strict_freq and int(new_opt["candidates"]) <= int(old_opt["candidates"]):
                continue
            if not strict_freq and int(new_opt["candidates"]) < int(old_opt["candidates"]):
                continue
            pairs.append(_make_pair(rec, len(pairs), slot, old_opt, new_opt))
    return pairs


def _greedy_output(rec: dict, fallback: bool = False) -> dict:
    return {"paper_id": rec["paper_id"], "text": rec["greedy_text"], "finish_reason": rec["greedy_finish"],
            "n_accepted": 0, "fallback": fallback}


def _apply_chosen_swaps(rec: dict, chosen: list[dict]) -> dict:
    if not chosen:
        return _greedy_output(rec)
    names = list(rec["incumbents"])
    for p in chosen:
        names[p["slot"]] = p["new_text"]
    joined = NAME_SEP.join(names)
    reparsed = read_names(joined, "stop")
    if len(reparsed) != len(rec["incumbents"]) or len(set(reparsed)) != len(reparsed):
        return _greedy_output(rec, fallback=True)
    return {"paper_id": rec["paper_id"], "text": joined, "finish_reason": "stop",
            "n_accepted": len(chosen), "fallback": False}


def apply_keep_replace(rec: dict, pairs: list[dict], mode: str = "rgr_v1", accept_mask=None) -> dict:
    """Apply Keep/Replace decisions simultaneously with reparse length and uniqueness guard."""
    if mode == "greedy" or not pairs:
        return _greedy_output(rec)
    if mode == "freq":
        chosen = [p for p in pairs if p["c_new"] > p["c_old"]]
    elif mode == "rgr_v1":
        chosen = [p for p in pairs if p["c_new"] > p["c_old"] and p["a_new"] > p["a_old"]]
    elif mode == "mask":
        if accept_mask is None or len(accept_mask) != len(pairs):
            raise ValueError(f"paper {rec['paper_id']}: accept_mask length mismatch")
        chosen = [p for p, ok in zip(pairs, accept_mask) if bool(ok)]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return _apply_chosen_swaps(rec, chosen)


def _greedy_one_to_one(rec: dict, eligible: list[dict], sort_key) -> dict:
    eligible = sorted(eligible, key=sort_key)
    used_slots, used_opts, chosen = set(), set(), []
    for p in eligible:
        if p["slot"] in used_slots or p["new_opt"] in used_opts:
            continue
        used_slots.add(p["slot"])
        used_opts.add(p["new_opt"])
        chosen.append(p)
    return _apply_chosen_swaps(rec, chosen)


def apply_rgr_rematch(rec: dict, max_challengers: int = 10) -> dict:
    """Zero-parameter RGR rematching on strict expanded proposals (c_new > c_old and A_new > A_old)."""
    pairs = build_expanded_pairs(rec, max_challengers=max_challengers, strict_freq=True)
    eligible = [p for p in pairs if p["a_new"] > p["a_old"]]
    return _greedy_one_to_one(rec, eligible, lambda p: (-(p["c_new"] - p["c_old"]), -(p["a_new"] - p["a_old"]), p["new_opt"], -p["old_opt"]))


def apply_rgr_unlocked_rule(rec: dict, max_challengers: int = 10) -> dict:
    """Identical-proposal rule control on rem_unlocked (c_new >= c_old and A_new > A_old, greedy by dA then dc)."""
    pairs = build_expanded_pairs(rec, max_challengers=max_challengers, strict_freq=False)
    eligible = [p for p in pairs if p["a_new"] > p["a_old"]]
    return _greedy_one_to_one(rec, eligible, lambda p: (-(p["a_new"] - p["a_old"]), -(p["c_new"] - p["c_old"]), p["new_opt"], -p["old_opt"]))


def apply_equal_budget_rule(records: list[dict], target_n_edits: int, max_challengers: int = 10) -> list[dict]:
    """Global zero-parameter rule control accepting up to target_n_edits rem_unlocked swaps ranked by dA then dc."""
    budget = max(0, int(target_n_edits))
    if budget == 0:
        return [_greedy_output(r) for r in records]
    cands: list[tuple[tuple, int, dict]] = []
    for ridx, rec in enumerate(records):
        for p in build_expanded_pairs(rec, max_challengers=max_challengers, strict_freq=False):
            if p["a_new"] > p["a_old"]:
                key = (-(p["a_new"] - p["a_old"]), -(p["c_new"] - p["c_old"]), rec["paper_id"], p["new_opt"], -p["old_opt"])
                cands.append((key, ridx, p))
    cands.sort(key=lambda item: item[0])
    chosen_by_rec: dict[int, list[dict]] = {i: [] for i in range(len(records))}
    used_slots: set[tuple[int, int]] = set()
    used_opts: set[tuple[int, int]] = set()
    accepted = 0
    for _, ridx, p in cands:
        if accepted >= budget:
            break
        sk, ok = (ridx, p["slot"]), (ridx, p["new_opt"])
        if sk in used_slots or ok in used_opts:
            continue
        used_slots.add(sk)
        used_opts.add(ok)
        chosen_by_rec[ridx].append(p)
        accepted += 1
    return [_apply_chosen_swaps(rec, chosen_by_rec[i]) for i, rec in enumerate(records)]


def apply_bipartite_utility(rec: dict, pairs: list[dict], utilities: np.ndarray, tau: float = 0.0) -> dict:
    """Exact max-weight one-to-one assignment over (slot -> challenger) edges with strict count/finite/key checks."""
    if not math.isfinite(float(tau)):
        raise ValueError(f"paper {rec['paper_id']}: non-finite tau={tau!r}")
    u_arr = np.asarray(utilities, dtype=np.float64)
    if u_arr.ndim != 1 or len(u_arr) != len(pairs):
        raise ValueError(f"paper {rec['paper_id']}: utility length {len(u_arr)} != pairs length {len(pairs)}")
    if not np.all(np.isfinite(u_arr)):
        raise ValueError(f"paper {rec['paper_id']}: non-finite utility values detected")
    if not pairs:
        return _greedy_output(rec)
    opt_by_id = {int(o["option"]): o for o in rec["options"]}
    inc_set, present = set(rec["incumbents"]), set(rec["present_slots"])
    seen_keys: set[tuple] = set()
    for idx, p in enumerate(pairs):
        if p.get("paper_id") != rec["paper_id"]:
            raise ValueError(f"pair[{idx}]: paper_id {p.get('paper_id')!r} != {rec['paper_id']!r}")
        slot, old_id, new_id = int(p["slot"]), int(p["old_opt"]), int(p["new_opt"])
        if slot not in present:
            raise ValueError(f"pair[{idx}]: invalid or unmatched incumbent slot {slot} on {rec['paper_id']}")
        if int(rec["by_text"][rec["incumbents"][slot]]["option"]) != old_id:
            raise ValueError(f"pair[{idx}]: old_opt {old_id} mismatch at slot {slot} on {rec['paper_id']}")
        if new_id not in opt_by_id or opt_by_id[new_id]["text"] != p["new_text"]:
            raise ValueError(f"pair[{idx}]: option/text mismatch for new_opt={new_id} on {rec['paper_id']}")
        if p["new_text"] in inc_set:
            raise ValueError(f"pair[{idx}]: challenger {p['new_text']!r} is already an incumbent on {rec['paper_id']}")
        pkey = (rec["paper_id"], slot, new_id)
        if pkey in seen_keys:
            raise ValueError(f"pair[{idx}]: duplicate pair key {pkey}")
        seen_keys.add(pkey)

    slots = sorted({int(p["slot"]) for p in pairs})
    new_opts = sorted({int(p["new_opt"]) for p in pairs})
    n_s, n_c = len(slots), len(new_opts)
    s_idx, c_idx = {s: i for i, s in enumerate(slots)}, {c: j for j, c in enumerate(new_opts)}

    gain = np.full((n_s, n_c + n_s), -1e9, dtype=np.float64)
    for i in range(n_s):
        gain[i, n_c + i] = 0.0
    pair_map: dict[tuple[int, int], dict] = {}
    for p, u in zip(pairs, u_arr):
        net = float(u) - float(tau)
        if net > 0.0:
            i, j = s_idx[int(p["slot"])], c_idx[int(p["new_opt"])]
            if net > gain[i, j]:
                gain[i, j] = net
                pair_map[(i, j)] = p
    row_ind, col_ind = linear_sum_assignment(-gain)
    chosen = [pair_map[(int(r), int(c))] for r, c in zip(row_ind, col_ind) if int(c) < n_c and (int(r), int(c)) in pair_map]
    return _apply_chosen_swaps(rec, chosen)


def label_pair_outcomes(rec: dict, pairs: list[dict], gold_authors: list[str]) -> list[dict]:
    """Exact L1-L4 delta_m, delta_h, delta_recall, and 3-class y_cls aligned with inference reparse fallback."""
    gold = tuple(gold_authors)
    gs = _cached_score(gold, rec["greedy_text"], rec["greedy_finish"])
    out = []
    for p in pairs:
        applied = _apply_chosen_swaps(rec, [p])
        es = gs if applied["fallback"] else _cached_score(gold, applied["text"], applied["finish_reason"])
        dm = int(es["m"] - gs["m"])
        out.append({
            **p,
            "delta_m": dm,
            "delta_h": int(es["h"] - gs["h"]),
            "delta_recall": float(es["recall"] - gs["recall"]),
            "y_cls": 1 if dm > 0 else (-1 if dm < 0 else 0),
            "fallback": bool(applied["fallback"]),
        })
    return out

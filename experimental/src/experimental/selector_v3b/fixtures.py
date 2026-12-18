"""Deterministic synthetic inputs of selector_v3b's tests and of its smoke check: paper rows in the layout of the V2 input bundles
(carbon-selector, learned_revision_gen/*.jsonl.gz: paper_id, part, block_id, citation_bin, greedy_text, greedy_finish,
gold, k, options) plus ``support_starts`` per option, and the split they belong to. No real paper, no real name.

The cases the contract asks for (design note 2026-12-18_selector_v3_inputs.md, A4): an empty pool, two spellings of one
person kept apart, an incumbent that is not in the pool, tied frequencies, an answer of no names, more challengers than
the top ten, an option without a span.
"""

from __future__ import annotations

import math

SPLIT_VERSION = "citation_502030_v1"
VIEW = {"task": "starts_choice", "model": "tiny-model", "model_revision": "rev0",
        "pool_run": "people/2026-01-01_tiny-model_starts-first8-v3", "greedy_origin": "paper_input",
        "prompt_hashes": {"A": "a" * 64}, "source_hashes": {"bundle": "b" * 64}}
MASS = 0.99


def option(number: int, text: str, starts: list[int], score: float, span: bool = True) -> dict:
    """One pool option with every V2 bundle field, all a fixed function of its number, its starts and its score."""
    p_yes = 1.0 / (1.0 + math.exp(-score))
    fmean_max = -1.0 - 0.1 * number
    row = {
        "option": number, "text": text, "candidates": len(starts), "support_starts": list(starts),
        "score": score, "l_yes": math.log(MASS * p_yes), "l_no": math.log(MASS * (1.0 - p_yes)), "label_mass": MASS,
        "has_path": 1, "path_prob_sum": 0.05 * len(starts), "path_mean_prob_sum": 0.06 * len(starts),
        "path_fmean_max": fmean_max, "path_fmean_mean": fmean_max - 0.05, "path_fsum_max": -20.0 - number,
        "start_rank_min": float(min(starts) + 1), "start_rank_mean": float(sum(starts) / len(starts) + 1),
        "start_logp_max": -0.5 * (min(starts) + 1), "first_pos_frac": 1.0 / number, "rel_pos_mean": 0.25,
        "cand0_present": int(0 in starts),
    }
    if span:
        mean_max = -0.8 - 0.05 * number
        row.update({"has_span": 1, "span_cov_frac": 1.0, "span_logp_mean_max": mean_max,
                    "span_logp_mean_avg": mean_max - 0.1, "span_logp_min_max": -2.0 - 0.1 * number,
                    "span_first_tok_logp_max": -1.5 - 0.1 * number, "span_minus_path_fmean": mean_max - fmean_max})
    else:                                   # the V2 bundle's encoding of "no span aligned": the flag 0 and zeros
        row.update({"has_span": 0, "span_cov_frac": 0.0, "span_logp_mean_max": 0.0, "span_logp_mean_avg": 0.0,
                    "span_logp_min_max": 0.0, "span_first_tok_logp_max": 0.0, "span_minus_path_fmean": 0.0})
    return row


def paper(paper_id: str, part: str, block_id: int, k: int, greedy_text: str, options: list[dict],
          gold: list[str], greedy_finish: str = "stop") -> dict:
    return {"paper_id": paper_id, "part": part, "citation_bin": "9-16", "block_id": block_id,
            "greedy_text": greedy_text, "greedy_finish": greedy_finish, "gold": {"authors": gold}, "k": k,
            "options": options}


def bundle_rows() -> list[dict]:
    """The five synthetic papers, in a fixed order."""
    basic = paper("p-basic", "build", 1, 8, "Ann Lee; Bob Kay; Cy Poe", [
        option(1, "Ann Lee", [0, 1, 2, 4, 6], 1.5),
        option(2, "Bob Kay", [0], -2.0),
        option(3, "A. Lee", [3, 5, 7], 0.5),             # a second spelling of Ann Lee: its own candidate
        option(4, "Dee Roe", [1, 2, 3, 5], 2.5),
        option(5, "Eve Fox", [7], -1.0, span=False),     # no span aligned
        option(6, "Fay Orr", [4, 6], 3.0),
    ], gold=["Ann Lee", "Dee Roe"])                      # "Cy Poe" (slot 2) is not in the pool
    empty = paper("p-empty", "tune", 2, 8, "Gus Hall", [], gold=["Hal Ives"])
    ties = paper("p-ties", "tune", 3, 16, "Ian Moss; Jo Park", [
        option(1, "Ian Moss", [0, 9], 0.25),
        option(2, "Jo Park", [0, 3], -0.75),
        option(3, "Kai Lund", [1, 2], 0.25),             # ties the incumbents' frequency
        option(4, "Lia Chen", [5, 12], 1.0),
        option(5, "Max Ito", [15], 4.0),                 # rarer than every incumbent: never a challenger
    ], gold=["Jo Park", "Lia Chen"])
    none = paper("p-none", "build", 4, 8, "none", [
        option(1, "Ned Ash", [1, 2], 0.0),
        option(2, "Oli Roy", [3], 1.0),
    ], gold=["Ned Ash"])
    many = paper("p-many", "build", 5, 32, "Pat Orr", [
        option(1, "Pat Orr", [0], -0.5),
        *(option(n, f"Rae {chr(63 + n)}. Sun", list(range(n, n + 1 + n % 3)), 0.1 * n - 0.4) for n in range(2, 14)),
    ], gold=["Rae C. Sun"])
    return [basic, empty, ties, none, many]


def split() -> dict:
    """The split the fixture papers belong to (adapter.load_split's layout), with one test paper nobody may read."""
    rows = bundle_rows()
    parts = {r["paper_id"]: r["part"] for r in rows}
    blocks = {r["paper_id"]: r["block_id"] for r in rows}
    return {"version": SPLIT_VERSION, "sha256": "c" * 64, "parts": {**parts, "p-test": "test"},
            "blocks": {**blocks, "p-test": 9}, "test_ids": {"p-test"},
            "counts": {"build": 3, "tune": 2, "test": 1}}

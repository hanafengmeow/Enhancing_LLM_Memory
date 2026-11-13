"""The study's inputs: BiPO's saved gold / greedy pairs of the known tune papers, joined with the unmodified model's
forward scores of the same two strings (BiPO's eval_pairs.jsonl, epoch 0), and checked before anything is scored.

One row per paper: ``paper_id, title, year, field, citation_bin, block_id, part, x_text`` (the open question in the
chat template, as BiPO scored it), ``gold, greedy`` (the two author lists, both
"initial. surname"), ``forward_gold, forward_greedy`` (log p of the list plus the end-of-turn token after the open
question, summed over its tokens), ``n_tokens_gold, n_tokens_greedy`` (the lists' token counts, the end-of-turn token
not counted), and what the read needs to split the papers afterwards: ``n_gold_names,
n_greedy_names, n_dup_greedy, cut_off, greedy_m`` (true authors the greedy answer already names).

Refused, never skipped: a pairs file whose sha256 is not the one BiPO's run recorded, a forward row without its pair or
a known pair with two non-empty, different sides without its forward row, a non-finite score.
"""

from __future__ import annotations

import math
from pathlib import Path

from shared_core.common.config import path
from shared_core.common.files import read_jsonl, sha256_file
from shared_core.common.runs import RunConfigError

VERSIONS = {"verbatim": ("y_plus", "y_minus"), "rewritten": ("y_plus_rewritten", "y_minus_rewritten")}
TOKEN_COUNTS = {"verbatim": ("n_tokens_y_plus", "n_tokens_y_minus"), "rewritten": ("n_tokens_y_plus_rewritten", "n_tokens_y_minus_rewritten")}


def inputs_dir() -> Path:
    return path("data") / "inputs"


def load_pairs(cfg: dict) -> list[dict]:
    """The study's rows (module docstring), in the pairs file's order."""
    if cfg["version"] not in VERSIONS:
        raise RunConfigError(f"version must be one of {sorted(VERSIONS)}, got {cfg['version']!r}")
    pairs_file, forward_file = inputs_dir() / cfg["pairs"], inputs_dir() / cfg["forward"]
    if sha256_file(pairs_file) != cfg["pairs_sha256"]:
        raise RunConfigError(f"{pairs_file}: its sha256 is not pairs_sha256 of the experiment file (BiPO's run scored another file)")
    forward = {}
    for r in read_jsonl(forward_file):
        if r["paper_id"] in forward:
            raise RunConfigError(f"{forward_file}: paper {r['paper_id']} has two rows")
        if not (math.isfinite(r["logp_pos"]) and math.isfinite(r["logp_neg"])):
            raise RunConfigError(f"{forward_file}: a non-finite score for paper {r['paper_id']}")
        forward[r["paper_id"]] = r
    pos, neg = VERSIONS[cfg["version"]]
    n_pos, n_neg = TOKEN_COUNTS[cfg["version"]]
    rows, unscored = [], []
    for p in read_jsonl(pairs_file):
        if p["group"] != cfg["group"]:
            continue
        gold, greedy = p[pos], p[neg]
        usable = bool(gold.strip()) and bool(greedy.strip()) and gold != greedy      # BiPO's two reasons to leave a pair out
        f = forward.pop(p["paper_id"], None)
        if f is None:
            if usable:
                unscored.append(p["paper_id"])
            continue
        if not usable:
            raise RunConfigError(f"{forward_file}: paper {p['paper_id']} has a forward row but an empty or identical pair")
        rows.append({"paper_id": p["paper_id"], "title": p["title"], "year": p["year"], "field": p["field"],
                     "citation_bin": p["citation_bin"], "block_id": p["block_id"], "part": p["part"], "gold": gold, "greedy": greedy,
                     "x_text": p["x_text"],
                     "forward_gold": f["logp_pos"], "forward_greedy": f["logp_neg"],
                     "n_tokens_gold": p[n_pos], "n_tokens_greedy": p[n_neg],
                     "n_gold_names": p["n_authors"], "n_greedy_names": p["n_y_minus_names"],
                     "n_dup_greedy": p["n_dup_y_minus"], "cut_off": p["finish_reason"] == "length", "greedy_m": p["m"]})
    if forward or unscored:
        raise RunConfigError(f"pairs and forward scores do not match: {len(forward)} forward rows without a {cfg['group']} pair, "
                             f"{len(unscored)} usable pairs without a forward row (e.g. {(list(forward) + unscored)[:3]})")
    if not rows:
        raise RunConfigError(f"{pairs_file}: no {cfg['group']} pair with a forward score")
    return rows


def title_pool(cfg: dict) -> list[dict]:
    """The papers a control title is drawn from (the build and tune papers): ``paper_id, title, field, citation_bin,
    block_id, part``. Papers of one block share an author key, so a control title of another block shares none; the
    selector is given no author column and no block id, and run.py counts the same-block picks afterwards."""
    pool = read_jsonl(inputs_dir() / cfg["titles"])
    if len({p["paper_id"] for p in pool}) != len(pool) or {p["part"] for p in pool} - {"build", "tune"}:
        raise RunConfigError(f"{cfg['titles']}: a paper twice, or a part other than build and tune")
    return pool


def years(cfg: dict) -> dict[str, int]:
    """The year of every pool paper (the open question names it)."""
    return {r["paper_id"]: r["year"] for r in read_jsonl(inputs_dir() / cfg["years"])}

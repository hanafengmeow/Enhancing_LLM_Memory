"""The read of a reverse_score run, per paper and per group of papers (scripts/reverse_score/read.py writes the tables):

    D_F        = F(gold) - F(greedy)                      summed log p of the answer after the open question (BiPO, epoch 0)
    D_F_tok    = F(gold)/n_gold - F(greedy)/n_greedy      per answer token (the end-of-turn token counted)
    D_R        = R_own(gold) - R_own(greedy)              summed log p of the paper's own title (the same tokens on both sides)
    D_R_ctrl   = mean over control titles of R_c(gold) - R_c(greedy)
    specific   = D_R - D_R_ctrl                           what the true list adds for THIS title beyond other titles
    *_tok      = the same per title token (a control title has another length than the own one)

With a forward pass over the same examples (scripts/reverse_score/run_forward.py), the forward direction gets the same
contrast: D_F_ctrl = mean over control titles of F_c(gold) - F_c(greedy), F_specific = D_F - D_F_ctrl (D_F from BiPO's
saved own-title scores), and their per-token forms.

No threshold is applied and nothing is called a pass: an exploratory read (research.md)."""

from __future__ import annotations

import statistics
from collections import defaultdict

from shared_core.common.runs import RunConfigError
from shared_core.stats.paired import bootstrap_ci

QUANTITIES = ("D_F", "D_F_tok", "D_R", "D_R_ctrl", "specific", "D_R_tok", "D_R_ctrl_tok", "specific_tok",
              "D_F_ctrl", "F_specific", "D_F_ctrl_tok", "F_specific_tok")


def paper_table(pairs: list[dict], scored: list[dict], drop_same_block: bool, forward_scored: list[dict] | None = None) -> list[dict]:
    """One row per paper (module docstring). A control title of the paper's own author block is left out when
    ``drop_same_block``; a paper without a usable control title has no D_R_ctrl and no specific part (empty cells)."""
    by = defaultdict(dict)
    for s in scored:
        by[s["paper_id"]][(s["side"], s["title_id"])] = s
    fwd = defaultdict(dict)
    for s in forward_scored or []:
        fwd[s["paper_id"]][(s["side"], s["title_id"])] = s
    out = []
    for p in pairs:
        ex = by.get(p["paper_id"])
        if ex is None:
            continue                                   # a --limit run scored the first papers only
        own = {side: ex[(side, p["paper_id"])] for side in ("gold", "greedy")}
        if own["gold"]["n_tokens"] != own["greedy"]["n_tokens"]:
            raise RunConfigError(f"paper {p['paper_id']}: its own title has another token count on the two sides")
        ids = sorted({t for (side, t), s in ex.items() if not s["own_title"] and not (drop_same_block and s["same_block"])})
        d_ctrl = [ex[("gold", t)]["sum_logp"] - ex[("greedy", t)]["sum_logp"] for t in ids]
        d_ctrl_tok = [ex[("gold", t)]["mean_logp"] - ex[("greedy", t)]["mean_logp"] for t in ids]
        n_gold, n_greedy = p["n_tokens_gold"] + 1, p["n_tokens_greedy"] + 1          # + the end-of-turn token BiPO scored
        row = {**{k: p[k] for k in ("paper_id", "citation_bin", "field", "block_id", "n_gold_names", "n_greedy_names",
                                    "n_dup_greedy", "cut_off", "greedy_m")},
               "n_title_tokens": own["gold"]["n_tokens"], "n_controls": len(ids),
               "F_gold": p["forward_gold"], "F_greedy": p["forward_greedy"],
               "R_own_gold": own["gold"]["sum_logp"], "R_own_greedy": own["greedy"]["sum_logp"],
               "D_F": p["forward_gold"] - p["forward_greedy"],
               "D_F_tok": p["forward_gold"] / n_gold - p["forward_greedy"] / n_greedy,
               "D_R": own["gold"]["sum_logp"] - own["greedy"]["sum_logp"],
               "D_R_tok": own["gold"]["mean_logp"] - own["greedy"]["mean_logp"]}
        row["D_R_ctrl"] = statistics.fmean(d_ctrl) if ids else None
        row["D_R_ctrl_tok"] = statistics.fmean(d_ctrl_tok) if ids else None
        row["specific"] = row["D_R"] - row["D_R_ctrl"] if ids else None
        row["specific_tok"] = row["D_R_tok"] - row["D_R_ctrl_tok"] if ids else None
        f = fwd.get(p["paper_id"])
        f_ids = [t for t in ids if f and ("gold", t) in f and ("greedy", t) in f]
        if forward_scored is not None and f_ids != ids:
            raise RunConfigError(f"paper {p['paper_id']}: the forward pass lacks a control title of the reverse pass")
        row["D_F_ctrl"] = statistics.fmean(f[("gold", t)]["sum_logp"] - f[("greedy", t)]["sum_logp"] for t in ids) if f and ids else None
        row["D_F_ctrl_tok"] = statistics.fmean(f[("gold", t)]["mean_logp"] - f[("greedy", t)]["mean_logp"] for t in ids) if f and ids else None
        row["F_specific"] = row["D_F"] - row["D_F_ctrl"] if row["D_F_ctrl"] is not None else None
        row["F_specific_tok"] = row["D_F_tok"] - row["D_F_ctrl_tok"] if row["D_F_ctrl_tok"] is not None else None
        out.append(row)
    return out


def groups_of(row: dict) -> list[str]:
    """The groups a paper is counted in: all, its list-length relation, the kinds of greedy answer the pairs file
    marks, and its citation bin."""
    g = ["all", "bin " + row["citation_bin"]]
    rel = row["n_greedy_names"] - row["n_gold_names"]
    g.append("greedy list longer" if rel > 0 else "greedy list shorter" if rel < 0 else "lists of equal length")
    g.append("greedy answer cut off" if row["cut_off"] else "greedy answer complete")
    g.append("greedy answer repeats a name" if row["n_dup_greedy"] else "greedy answer without repeats")
    g.append("greedy answer names a true author" if row["greedy_m"] else "greedy answer names no true author")
    return g


def summarize(table: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    members = defaultdict(list)
    for r in table:
        for g in groups_of(r):
            members[g].append(r)
    out = []
    for g, rows in members.items():
        for q in QUANTITIES:
            vals = [(r[q], r["block_id"]) for r in rows if r[q] is not None]
            if not vals:
                continue
            x, blocks = [v for v, _ in vals], [b for _, b in vals]
            low, high = bootstrap_ci(x, n_boot, seed, level, blocks=blocks)
            out.append({"group": g, "quantity": q, "n": len(x), "mean": statistics.fmean(x), "median": statistics.median(x),
                        "share_above_0": sum(v > 0 for v in x) / len(x), "ci_low": low, "ci_high": high})
    return out


def cross(table: list[dict]) -> list[dict]:
    """Papers by which score favours the true list: forward (D_F > 0), reverse on the own title (D_R > 0), the
    title-specific reverse part (specific > 0) and, with a forward pass, the title-specific forward part (F_specific > 0);
    papers without the two values of a row (no control title, no forward pass) are left out of it."""
    out = []
    for a, b in (("D_F", "D_R"), ("D_F", "specific"), ("D_F_tok", "specific_tok"), ("D_R", "specific"),
                 ("F_specific", "specific"), ("F_specific_tok", "specific_tok")):
        rows = [r for r in table if r[a] is not None and r[b] is not None]
        for fa in (True, False):
            for fb in (True, False):
                out.append({"first": a, "second": b, "first_favours_gold": fa, "second_favours_gold": fb,
                            "papers": sum((r[a] > 0) == fa and (r[b] > 0) == fb for r in rows), "of": len(rows)})
    return out

"""L1-L4 panel evaluation, 13-bin citation slices (+ >1024), strict paired bootstrap, and total verification."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from shared_core.authorship.metrics.answers import matched_gold_indices, score_answer, transitions
from shared_core.stats.paired import bootstrap_ci

CITATION_BINS_13 = (
    "0-2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128",
    "129-256", "257-512", "513-1024", "1025-2048", "2049-4096", "4097+",
)
HIGH_CIT_BINS = ("513-1024", "1025-2048", "2049-4096", "4097+")
HIGH_CIT_GT1024_BINS = ("1025-2048", "2049-4096", "4097+")
COLD_CIT_BINS = ("0-2", "3-4", "5-8", "9-16", "17-32")


@lru_cache(maxsize=500_000)
def cached_score_answer(gold: tuple[str, ...], text: str, finish_reason: str) -> dict:
    """Cached L1-L4 score_answer wrapper."""
    return score_answer(list(gold), text, finish_reason)


@lru_cache(maxsize=500_000)
def cached_matched_indices(gold: tuple[str, ...], text: str, finish_reason: str) -> tuple[int, ...]:
    """Cached L1-L4 matched_gold_indices wrapper."""
    return tuple(matched_gold_indices(list(gold), text, finish_reason))


def score_policy_fast(papers: list[dict], outputs: list[dict]) -> dict:
    """Lightweight cached scorer with strict length and paper_id order validation."""
    if len(papers) != len(outputs):
        raise ValueError(f"score_policy_fast length mismatch: {len(papers)} papers vs {len(outputs)} outputs")
    tot_rec = tot_lost_perf = n_edits = 0
    recalls = []
    for paper, out in zip(papers, outputs):
        if paper["paper_id"] != out["paper_id"]:
            raise ValueError(f"score_policy_fast paper_id mismatch: {paper['paper_id']} vs {out['paper_id']}")
        gold = tuple(paper["gold"]["authors"])
        gs = cached_score_answer(gold, paper["greedy_text"], paper["greedy_finish"])
        ps = cached_score_answer(gold, out["text"], out["finish_reason"])
        tot_rec += ps["m"] - gs["m"]
        tot_lost_perf += int(gs["perfect"] == 1 and ps["perfect"] == 0)
        n_edits += int(out["n_accepted"])
        recalls.append(ps["recall"])
    n = len(papers)
    return {
        "recall_pct": 100.0 * float(np.mean(recalls)) if n else 0.0,
        "net_m": int(tot_rec),
        "lost_perfect": int(tot_lost_perf),
        "n_edits": int(n_edits),
    }


def score_policy_outputs(papers: list[dict], outputs: list[dict]) -> dict:
    """Full L1-L4 scoring without legacy group labels."""
    if len(papers) != len(outputs):
        raise ValueError(f"{len(papers)} papers vs {len(outputs)} outputs")
    per_paper = []
    tot_m = tot_ms = tot_h = tot_u = 0
    tot_ret = tot_rec = tot_lost = 0
    tot_perf = tot_gperf = tot_kept_perf = tot_lost_perf = 0
    changed = n_edits = fallbacks = 0

    for paper, out in zip(papers, outputs):
        if paper["paper_id"] != out["paper_id"]:
            raise ValueError(f"paper order mismatch: {paper['paper_id']} vs {out['paper_id']}")
        gold = tuple(paper["gold"]["authors"])
        gs = cached_score_answer(gold, paper["greedy_text"], paper["greedy_finish"])
        ps = cached_score_answer(gold, out["text"], out["finish_reason"])
        g_idx = list(cached_matched_indices(gold, paper["greedy_text"], paper["greedy_finish"]))
        p_idx = list(cached_matched_indices(gold, out["text"], out["finish_reason"]))
        tr = transitions(g_idx, p_idx)
        n_ret, n_rec, n_lost = len(tr["retained"]), len(tr["recovered"]), len(tr["lost"])
        kept_perf = int(gs["perfect"] == 1 and ps["perfect"] == 1)
        lost_perf = int(gs["perfect"] == 1 and ps["perfect"] == 0)

        tot_m += ps["m"]; tot_ms += ps["m_strict"]; tot_h += ps["h"]; tot_u += ps["u"]
        tot_ret += n_ret; tot_rec += n_rec; tot_lost += n_lost
        tot_perf += ps["perfect"]; tot_gperf += gs["perfect"]
        tot_kept_perf += kept_perf; tot_lost_perf += lost_perf
        changed += int(out["n_accepted"] > 0)
        n_edits += int(out["n_accepted"])
        fallbacks += int(bool(out.get("fallback")))

        per_paper.append({
            "paper_id": paper["paper_id"], "block_id": paper["block_id"],
            "part": paper["part"], "citation_bin": paper.get("citation_bin"),
            "text": out["text"], "finish_reason": out["finish_reason"],
            "m": ps["m"], "m_strict": ps["m_strict"], "h": ps["h"], "u": ps["u"],
            "coverage": ps["coverage"], "recall": ps["recall"], "perfect": ps["perfect"],
            "greedy_m": gs["m"], "greedy_h": gs["h"], "greedy_recall": gs["recall"], "greedy_perfect": gs["perfect"],
            "retained": n_ret, "recovered": n_rec, "lost": n_lost, "net_m": ps["m"] - gs["m"],
            "kept_perfect": kept_perf, "lost_perfect": lost_perf,
            "n_accepted": int(out["n_accepted"]), "fallback": int(bool(out.get("fallback"))),
        })

    n = len(per_paper)
    summary = {
        "n_papers": n, "m": tot_m, "m_per_100": 100.0 * tot_m / n if n else 0.0,
        "m_strict": tot_ms, "m_strict_per_100": 100.0 * tot_ms / n if n else 0.0,
        "h": tot_h, "h_per_100": 100.0 * tot_h / n if n else 0.0, "u": tot_u,
        "coverage_pct": 100.0 * float(np.mean([r["coverage"] for r in per_paper])) if n else 0.0,
        "recall_pct": 100.0 * float(np.mean([r["recall"] for r in per_paper])) if n else 0.0,
        "retained": tot_ret, "recovered": tot_rec, "lost": tot_lost, "net_m": tot_rec - tot_lost,
        "perfect": tot_perf, "greedy_perfect": tot_gperf,
        "kept_perfect": tot_kept_perf, "lost_perfect": tot_lost_perf,
        "changed_papers": changed, "n_edits": n_edits, "fallbacks": fallbacks,
    }
    return {"per_paper": per_paper, "summary": summary}


def _slice_row(protocol: str, model_tag: str, sname: str, policy: str, sub: list[dict]) -> dict:
    return {
        "protocol": protocol, "model": model_tag, "slice": sname, "policy": policy, "n_papers": len(sub),
        "m": sum(r["m"] for r in sub), "m_strict": sum(r["m_strict"] for r in sub),
        "h": sum(r["h"] for r in sub),
        "coverage_pct": 100.0 * float(np.mean([r["coverage"] for r in sub])) if sub else 0.0,
        "recall_pct": 100.0 * float(np.mean([r["recall"] for r in sub])) if sub else 0.0,
        "recovered": sum(r["recovered"] for r in sub), "lost": sum(r["lost"] for r in sub),
        "net_m": sum(r["net_m"] for r in sub),
        "kept_perfect": sum(r["kept_perfect"] for r in sub), "lost_perfect": sum(r["lost_perfect"] for r in sub),
    }


def compute_citation_slices(protocol: str, model_tag: str, policy: str,
                            papers: list[dict], scored_per_paper: list[dict]) -> list[dict]:
    """Slice summary over all, >512, >1024, cold <=32, greedy_perfect_only, and all 13 individual citation bins."""
    if len(papers) != len(scored_per_paper):
        raise ValueError(f"compute_citation_slices length mismatch: {len(papers)} vs {len(scored_per_paper)}")
    high_set, gt1024_set, cold_set = set(HIGH_CIT_BINS), set(HIGH_CIT_GT1024_BINS), set(COLD_CIT_BINS)
    masks: list[tuple[str, list[int]]] = [
        ("all", list(range(len(papers)))),
        ("high_cit_gt512", [i for i, p in enumerate(papers) if p.get("citation_bin") in high_set]),
        ("high_cit_gt1024", [i for i, p in enumerate(papers) if p.get("citation_bin") in gt1024_set]),
        ("cold_le32", [i for i, p in enumerate(papers) if p.get("citation_bin") in cold_set]),
        ("greedy_perfect_only", [i for i, sc in enumerate(scored_per_paper) if sc["greedy_perfect"] == 1]),
    ]
    for bname in CITATION_BINS_13:
        masks.append((f"bin:{bname}", [i for i, p in enumerate(papers) if p.get("citation_bin") == bname]))
    return [_slice_row(protocol, model_tag, sname, policy, [scored_per_paper[i] for i in idxs]) for sname, idxs in masks]


def paired_contrast(per_a: list[dict], per_b: list[dict], blocks: list[str],
                    n_boot: int, seed: int, ci_level: float) -> dict:
    """Paired A - B differences with strict length, paper_id, and block_id alignment checks."""
    if not (len(per_a) == len(per_b) == len(blocks)):
        raise ValueError(f"paired_contrast length mismatch: a={len(per_a)}, b={len(per_b)}, blocks={len(blocks)}")
    for idx, (a, b, blk) in enumerate(zip(per_a, per_b, blocks)):
        if a["paper_id"] != b["paper_id"]:
            raise ValueError(f"paired_contrast paper_id mismatch at {idx}: {a['paper_id']} vs {b['paper_id']}")
        if str(a["block_id"]) != str(b["block_id"]) or str(a["block_id"]) != str(blk):
            raise ValueError(f"paired_contrast block_id mismatch at {idx} ({a['paper_id']}): {a['block_id']} / {b['block_id']} / {blk}")
    dm = np.array([100.0 * (a["m"] - b["m"]) for a, b in zip(per_a, per_b)], dtype=float)
    d_cov = np.array([100.0 * (a["coverage"] - b["coverage"]) for a, b in zip(per_a, per_b)], dtype=float)
    d_rec = np.array([100.0 * (a["recall"] - b["recall"]) for a, b in zip(per_a, per_b)], dtype=float)
    rec_lo, rec_hi = bootstrap_ci(d_rec, n_boot=n_boot, seed=seed, level=ci_level, blocks=blocks)
    cov_lo, cov_hi = bootstrap_ci(d_cov, n_boot=n_boot, seed=seed, level=ci_level, blocks=blocks)
    m_lo, m_hi = bootstrap_ci(dm, n_boot=n_boot, seed=seed, level=ci_level, blocks=blocks)
    return {
        "n_papers": len(per_a), "d_m_per_100": float(dm.mean()), "m_ci_low": m_lo, "m_ci_high": m_hi,
        "d_coverage_pp": float(d_cov.mean()), "cov_ci_low": cov_lo, "cov_ci_high": cov_hi,
        "d_recall_pp": float(d_rec.mean()), "recall_ci_low": rec_lo, "recall_ci_high": rec_hi,
        "recall_wins": int((d_rec > 1e-12).sum()), "recall_losses": int((d_rec < -1e-12).sum()),
    }


def verify_per_paper_totals(summary: dict, per_paper: list[dict]) -> None:
    """Independently recompute totals from per-paper rows and enforce exact parity."""
    checks = {
        "n_papers": len(per_paper),
        "m": sum(r["m"] for r in per_paper),
        "m_strict": sum(r["m_strict"] for r in per_paper),
        "h": sum(r["h"] for r in per_paper),
        "recovered": sum(r["recovered"] for r in per_paper),
        "lost": sum(r["lost"] for r in per_paper),
        "net_m": sum(r["recovered"] for r in per_paper) - sum(r["lost"] for r in per_paper),
        "kept_perfect": sum(r["kept_perfect"] for r in per_paper),
        "lost_perfect": sum(r["lost_perfect"] for r in per_paper),
    }
    for k, expected in checks.items():
        if int(summary[k]) != int(expected):
            raise ValueError(f"per_paper parity failed for {k}: summary={summary[k]} vs recomputed={expected}")

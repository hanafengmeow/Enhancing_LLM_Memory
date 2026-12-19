"""Paired contrast specs, item/author transitions, oracle union, and block-bootstrap CIs."""

from __future__ import annotations

from itertools import combinations
import math

from shared_core.authorship.metrics.answers import transitions as author_transitions
from shared_core.stats.paired import bootstrap_ci

from ..common.prompts_matrix import STRUCTURED_FORMATS

WRAPPERS = ("raw", "chat")
SHOT_COUNTS = (0, 3)


def _baseline_cells(task: str) -> tuple[str, str]:
    if task in ("paper", "popqa"):
        return "nl_chat_0", "nl_chat_3"
    if task.startswith("popqa_diag_"):
        return "chat0", "chat3"
    raise ValueError(f"unknown task {task!r}")


def _make_spec(contrast_kind: str, factor: str, cell_a: str, cell_b: str) -> dict:
    return {
        "contrast_id": f"{cell_a}_minus_{cell_b}",
        "contrast_kind": contrast_kind,
        "factor": factor,
        "cell_a": cell_a,
        "cell_b": cell_b,
    }


def contrast_specs(task: str, available_cells: list[str] | set[str]) -> list[dict]:
    """Build scheme and single-factor contrast specs filtered to available_cells."""
    base0, base3 = _baseline_cells(task)
    ordered = sorted(available_cells) if isinstance(available_cells, set) else list(dict.fromkeys(available_cells))
    present = set(ordered)
    specs: list[dict] = []

    def add(kind: str, factor: str, cell_a: str, cell_b: str) -> None:
        if cell_a in present and cell_b in present:
            specs.append(_make_spec(kind, factor, cell_a, cell_b))

    for cell in ordered:
        if cell not in ("nl_chat_0", "chat0"):
            add("scheme", "scheme_vs_nl_chat_0", cell, base0)
    for cell in ordered:
        if cell not in ("nl_chat_3", "chat3"):
            add("scheme", "scheme_vs_nl_chat_3", cell, base3)
    for fmt in STRUCTURED_FORMATS:
        for wrapper in WRAPPERS:
            add("single_factor", "shots", f"{fmt}_{wrapper}_3", f"{fmt}_{wrapper}_0")
    if task == "paper":
        add("single_factor", "shots", "bib3", "bib0")
        add("single_factor", "paper_bridge", "list3_bibnames", "list3")
        add("single_factor", "paper_bridge", "bib3", "list3_bibnames")
    for wrapper in WRAPPERS:
        for shots in SHOT_COUNTS:
            for fmt_a, fmt_b in combinations(STRUCTURED_FORMATS, 2):
                add("single_factor", "format", f"{fmt_a}_{wrapper}_{shots}", f"{fmt_b}_{wrapper}_{shots}")
            if wrapper == "raw":
                for fmt in STRUCTURED_FORMATS:
                    add("single_factor", "format", f"{fmt}_raw_{shots}", f"nl_raw_{shots}")
    for fmt in STRUCTURED_FORMATS:
        for shots in SHOT_COUNTS:
            add("single_factor", "wrapper", f"{fmt}_raw_{shots}", f"{fmt}_chat_{shots}")
    return specs


def paper_transitions(
    cell_scores: list[dict], baseline_scores: list[dict], *, cohort: str, cell: str, baseline: str,
) -> dict:
    """Compute exact author-level and paper-level transitions vs baseline."""
    retained_m = recovered_m = lost_m = 0
    both_hit = paper_gained = paper_lost = neither_hit = 0
    for a, b in zip(cell_scores, baseline_scores, strict=True):
        tr = author_transitions(b["matched_indices"], a["matched_indices"])
        retained_m += len(tr["retained"])
        recovered_m += len(tr["recovered"])
        lost_m += len(tr["lost"])
        b_hit, a_hit = bool(b["matched_indices"]), bool(a["matched_indices"])
        if b_hit and a_hit:
            both_hit += 1
        elif a_hit:
            paper_gained += 1
        elif b_hit:
            paper_lost += 1
        else:
            neither_hit += 1
    n = len(cell_scores)
    baseline_m = retained_m + lost_m
    cell_m = retained_m + recovered_m
    return {
        "cohort": cohort, "cell": cell, "baseline": baseline, "n": n,
        "retained_m": retained_m, "recovered_m": recovered_m, "lost_m": lost_m,
        "net_m": recovered_m - lost_m, "union_m": retained_m + recovered_m + lost_m,
        "baseline_m": baseline_m, "cell_m": cell_m,
        "greedy_author_retention": retained_m / baseline_m if baseline_m else None,
        "greedy_author_loss_rate": lost_m / baseline_m if baseline_m else None,
        "both_hit": both_hit, "paper_gained": paper_gained, "paper_lost": paper_lost,
        "neither_hit": neither_hit,
        "oracle_union_any_rate": (both_hit + paper_gained + paper_lost) / n if n else None,
    }


def popqa_transitions(
    cell_scores: list[dict], baseline_scores: list[dict], *, stratum: str, cell: str, baseline: str,
) -> dict:
    """Compute exact PopQA row-level transitions vs baseline."""
    retained = recovered = lost = both_wrong = 0
    for a, b in zip(cell_scores, baseline_scores, strict=True):
        b_ok, a_ok = b["main_correct"] == 1, a["main_correct"] == 1
        if b_ok and a_ok:
            retained += 1
        elif a_ok:
            recovered += 1
        elif b_ok:
            lost += 1
        else:
            both_wrong += 1
    n, denom = len(cell_scores), retained + lost
    return {
        "stratum": stratum, "cell": cell, "baseline": baseline, "n": n,
        "retained_correct": retained, "recovered_correct": recovered,
        "lost_correct": lost, "both_wrong": both_wrong,
        "net_acc": (recovered - lost) / n if n else None,
        "greedy_loss_rate": lost / denom if denom else None,
        "oracle_union_acc": (retained + recovered + lost) / n if n else None,
    }


def _select_indices(length: int, mask: list[bool] | None) -> list[int]:
    if mask is None:
        return list(range(length))
    if len(mask) != length:
        raise ValueError(f"mask length {len(mask)} != item count {length}")
    return [i for i, keep in enumerate(mask) if keep]


def _check_arm_lengths(scores_by_cell: dict[str, list[dict]], baseline_scores: list[dict] | None) -> int:
    lengths = [len(v) for v in scores_by_cell.values()]
    if baseline_scores is not None:
        lengths.append(len(baseline_scores))
    if not lengths:
        return 0
    if len(set(lengths)) != 1:
        raise ValueError(f"mismatched score list lengths: {lengths}")
    return lengths[0]


def multi_format_oracle_union(
    task: str, scores_by_cell: dict[str, list[dict]], baseline_scores: list[dict] | None,
    *, cohort: str, mask: list[bool] | None = None,
) -> dict:
    """Compute oracle union coverage across all cells (and optional baseline)."""
    total_n = _check_arm_lengths(scores_by_cell, baseline_scores)
    idxs = _select_indices(total_n, mask)
    n, n_cells = len(idxs), len(scores_by_cell)
    arms = list(scores_by_cell.values()) + ([baseline_scores] if baseline_scores is not None else [])
    if task == "paper":
        union_m_sum = union_any_sum = base_m_sum = base_any_sum = 0
        for i in idxs:
            union_idx: set[int] = set()
            for arm in arms:
                union_idx.update(arm[i]["matched_indices"])
            union_m_sum += len(union_idx)
            union_any_sum += int(bool(union_idx))
            if baseline_scores is not None:
                base_idx = set(baseline_scores[i]["matched_indices"])
                base_m_sum += len(base_idx)
                base_any_sum += int(bool(base_idx))
        return {
            "cohort": cohort, "n": n, "n_cells": n_cells,
            "union_m_mean": union_m_sum / n if n else None,
            "union_any_rate": union_any_sum / n if n else None,
            "baseline_m_mean": (base_m_sum / n if n else None) if baseline_scores is not None else None,
            "baseline_any_rate": (base_any_sum / n if n else None) if baseline_scores is not None else None,
        }
    if task == "popqa" or task.startswith("popqa_diag_"):
        union_ok = sum(int(any(arm[i]["main_correct"] == 1 for arm in arms)) for i in idxs)
        base_ok = sum(int(baseline_scores[i]["main_correct"] == 1) for i in idxs) if baseline_scores is not None else 0
        return {
            "cohort": cohort, "n": n, "n_cells": n_cells,
            "union_acc": union_ok / n if n else None,
            "baseline_acc": (base_ok / n if n else None) if baseline_scores is not None else None,
        }
    raise ValueError(f"unknown task {task!r}")


def _is_valid_number(value: object) -> bool:
    return value is not None and not math.isnan(float(value))


def compute_contrasts(
    task: str, scores_by_cell: dict[str, list[dict]], blocks: list,
    *, cohort: str, mask: list[bool] | None = None,
    metrics: tuple[str, ...], n_boot: int, seed: int, ci_level: float,
) -> list[dict]:
    """Compute paired mean differences and block-bootstrap CIs for all valid contrasts."""
    total_n = _check_arm_lengths(scores_by_cell, None)
    if len(blocks) != total_n:
        raise ValueError(f"blocks length {len(blocks)} != item count {total_n}")
    idxs = _select_indices(total_n, mask)
    rows: list[dict] = []
    for spec in contrast_specs(task, list(scores_by_cell)):
        arm_a, arm_b = scores_by_cell[spec["cell_a"]], scores_by_cell[spec["cell_b"]]
        for metric in metrics:
            vals_a: list[float] = []
            vals_b: list[float] = []
            diffs: list[float] = []
            kept_blocks: list = []
            for i in idxs:
                raw_a, raw_b = arm_a[i][metric], arm_b[i][metric]
                if _is_valid_number(raw_a) and _is_valid_number(raw_b):
                    fa, fb = float(raw_a), float(raw_b)
                    vals_a.append(fa)
                    vals_b.append(fb)
                    diffs.append(fa - fb)
                    kept_blocks.append(blocks[i])
            n = len(diffs)
            if n == 0:
                mean_a = mean_b = diff = ci_low = ci_high = None
            else:
                mean_a, mean_b, diff = sum(vals_a) / n, sum(vals_b) / n, sum(diffs) / n
                lo, hi = bootstrap_ci(diffs, n_boot, seed, ci_level, blocks=kept_blocks)
                ci_low = None if math.isnan(lo) else lo
                ci_high = None if math.isnan(hi) else hi
            rows.append({
                "cohort": cohort, "contrast_id": spec["contrast_id"],
                "contrast_kind": spec["contrast_kind"], "factor": spec["factor"],
                "cell_a": spec["cell_a"], "cell_b": spec["cell_b"], "metric": metric,
                "n": n, "mean_a": mean_a, "mean_b": mean_b, "diff": diff,
                "ci_low": ci_low, "ci_high": ci_high,
            })
    return rows

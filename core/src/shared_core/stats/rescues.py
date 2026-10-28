"""Rescued and lost papers (from elm.stages.evaluate.rescues: best_level copied; the two masks are its
rescues_table lines df["rescued"] / df["lost"])."""

from __future__ import annotations

import math

import numpy as np


def best_level(levels: list[float]) -> int | None:
    """The best (lowest) match level of an answer's matched pairs as one of MATCH_LEVELS: 3.5 (the full given name
    with its components swapped) counts as 4, as the strict match treats it (panel.STRICT_THRESHOLD); None without a pair."""
    return int(math.ceil(min(levels))) if levels else None


def rescued_lost(base_m, pushed_m) -> tuple[np.ndarray, np.ndarray]:
    """(rescued, lost) per paper: M 0 unpushed and above 0 pushed; the reverse."""
    base, pushed = np.asarray(base_m, dtype=float), np.asarray(pushed_m, dtype=float)
    return (base == 0) & (pushed > 0), (base > 0) & (pushed == 0)

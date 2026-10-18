"""The parts each group of a split from a label run goes to, and their shares per citation bin (base.yaml
split.group_fractions; docs/experiment_design.md step 3): checked here, put in words for the card (``part_rule``).
A group without fractions gets no part and is not in split.csv."""

from __future__ import annotations

from ...common.config import ConfigError
from ..label.results import GROUPS
from .results import PARTS

NO_PART = "no part (not in split.csv)"   # the rule of a group that split.group_fractions does not list


def check_group_fractions(group_fractions) -> dict[str, dict[str, float]]:
    """base.yaml split.group_fractions, checked: ``{group: {part: share}}`` for groups of label/results.GROUPS, parts of
    PARTS, shares >= 0 that sum to 1 with at least one above 0 (ConfigError otherwise). Example: ``{"known": {"build":
    0.5, "tune": 0.1, "test": 0.4}, "unknown": {"tune": 0.5, "test": 0.5}}``: recalled and notsure get no part."""
    where = "config/base.yaml split.group_fractions"
    if not isinstance(group_fractions, dict) or not group_fractions:
        raise ConfigError(f"{where} must map groups to their parts' shares, got {group_fractions!r}")
    out = {}
    for group, shares in group_fractions.items():
        if group not in GROUPS:
            raise ConfigError(f"{where}: {group!r} is not a group (the groups are {GROUPS})")
        if not isinstance(shares, dict) or set(shares) - set(PARTS):
            raise ConfigError(f"{where}.{group} must map parts of {PARTS} to shares, got {shares!r}")
        values = {p: float(shares[p]) for p in PARTS if p in shares}
        if any(v < 0 for v in values.values()) or not any(v > 0 for v in values.values()) or abs(sum(values.values()) - 1) > 1e-6:
            raise ConfigError(f"{where}.{group}: the shares must be >= 0, not all 0, and sum to 1; got {shares!r}")
        out[group] = values
    return out


def part_rule(fractions: dict[str, dict[str, float]]) -> dict[str, str]:
    """The card's ``group_rule``: every group's parts in words, e.g. ``build 50% / tune 10% / test 40% per citation bin
    (split.group_fractions); whole blocks in one part``, and NO_PART for a group without fractions."""
    def words(shares):
        return " / ".join(f"{p} {shares[p]:.0%}" for p in PARTS if shares.get(p, 0) > 0)
    return {g: (f"{words(fractions[g])} per citation bin (split.group_fractions); whole blocks in one part"
                if g in fractions else NO_PART) for g in GROUPS}

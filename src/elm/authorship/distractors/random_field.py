"""random_field (version 1): the three wrong options are random authors of the same field; no name
overlaps the true list. Easy."""

from __future__ import annotations

NAME = "random_field"


def build(builder, paper: dict):
    """One MC item for ``paper`` from the old team's ``DistractorBuilder`` (options, correct_index, fell_back)."""
    return builder.random_field(paper)

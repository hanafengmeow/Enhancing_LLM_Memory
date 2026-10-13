"""same_field_swap (version 2): each wrong option is the true list with ONE name replaced by an author
of the same field. Hard: the model must know every author."""

from __future__ import annotations

NAME = "same_field_swap"


def build(builder, paper: dict):
    """One MC item for ``paper`` from the old team's ``DistractorBuilder`` (options, correct_index, fell_back)."""
    return builder.same_field_swap(paper)

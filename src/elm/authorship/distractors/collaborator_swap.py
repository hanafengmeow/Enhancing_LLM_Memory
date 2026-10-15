"""collaborator_swap (the old team's hardest construction): each wrong option is the true list with
ONE name replaced by a real co-author of the paper's first author (the first author itself is never
replaced, unless the paper has a single author). Every option is a plausible team.

The co-authors come from Semantic Scholar (stages/prepare/fetch/collaborators_s2.py). With fewer than
``MIN_COLLABORATORS`` usable co-authors the old team's code falls back to
same_field_swap; the item then says ``fell_back``.
"""

from __future__ import annotations

NAME = "collaborator_swap"
MIN_COLLABORATORS = 3  # same as the old team


def build(builder, paper: dict, collaborators: list[str]):
    """One MC item for ``paper`` from the old team's ``DistractorBuilder`` and the co-authors of its first author."""
    return builder.collaborator_swap(paper, collaborators)

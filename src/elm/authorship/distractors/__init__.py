"""Ways to build the wrong options of a multiple-choice question: one file per method, registered here.
The mode names are defined once, in the method files (``NAME``)."""

from __future__ import annotations

from . import coauthor, collaborator_swap, random_field, real_team, same_field_swap

RANDOM_FIELD = random_field.NAME
SAME_FIELD_SWAP = same_field_swap.NAME
COLLABORATOR_SWAP = collaborator_swap.NAME
REAL_TEAM = real_team.NAME   # plan v3's "team" kind: real author lists of other papers (stages/prepare/team_items.py)
COAUTHOR = coauthor.NAME     # plan v3's "coauthor" kind: one position, three real co-authors (stages/prepare/coauthor_items.py)

# Methods the old team's sampler builds from the field pools alone (no outside data).
SAMPLED = {m.NAME: m for m in (random_field, same_field_swap)}
# Every method of the old team's builder; collaborator_swap also needs the fetched co-authors (stages/prepare/fetch/collaborators_s2.py).
METHODS = {**SAMPLED, COLLABORATOR_SWAP: collaborator_swap}

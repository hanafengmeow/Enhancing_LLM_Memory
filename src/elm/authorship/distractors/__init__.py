"""Ways to build the wrong options of a multiple-choice question: one file per method, registered here.
The mode names are defined once, in the method files (``NAME``)."""

from __future__ import annotations

from . import collaborator_swap, random_field, same_field_swap

RANDOM_FIELD = random_field.NAME
SAME_FIELD_SWAP = same_field_swap.NAME
COLLABORATOR_SWAP = collaborator_swap.NAME

# Methods the old team's sampler builds from the field pools alone (no outside data).
SAMPLED = {m.NAME: m for m in (random_field, same_field_swap)}
# Every method; collaborator_swap also needs the fetched co-authors (collaborators.py).
METHODS = {**SAMPLED, COLLABORATOR_SWAP: collaborator_swap}

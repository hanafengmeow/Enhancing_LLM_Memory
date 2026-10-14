"""The registry of the ways to build wrong MC options: one file per method, names defined once."""

from elm.authorship import distractors
from elm.authorship.distractors import collaborator_swap, random_field, real_team, same_field_swap


def test_registry_lists_every_method_by_its_own_name():
    assert distractors.RANDOM_FIELD == random_field.NAME == "random_field"
    assert distractors.SAME_FIELD_SWAP == same_field_swap.NAME == "same_field_swap"
    assert distractors.COLLABORATOR_SWAP == collaborator_swap.NAME == "collaborator_swap"
    assert distractors.REAL_TEAM == real_team.NAME == "real_team"
    assert list(distractors.SAMPLED) == ["random_field", "same_field_swap"]
    assert list(distractors.METHODS) == ["random_field", "same_field_swap", "collaborator_swap"]  # the old team's builder only

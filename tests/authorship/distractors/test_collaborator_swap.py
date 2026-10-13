"""collaborator_swap: ONE name replaced by a real co-author of the first author (fallback below 3)."""

from elm.authorship.distractors import collaborator_swap


def test_too_few_collaborators_fall_back(builder, paper):
    assert collaborator_swap.MIN_COLLABORATORS == 3
    assert collaborator_swap.build(builder, paper, ["Zed Qqqone"]).fell_back is True
    item = collaborator_swap.build(builder, paper, ["Zed Qqqone", "Yan Qqqtwo", "Xia Qqqthree", "Wim Qqqfour"])
    assert item.fell_back is False and item.options[item.correct_index] == paper["authors"]

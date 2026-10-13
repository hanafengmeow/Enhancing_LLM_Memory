"""same_field_swap: each wrong option is the true list with ONE name replaced."""

from elm.authorship.distractors import same_field_swap


def test_each_wrong_option_swaps_exactly_one_name(builder, paper):
    true = paper["authors"]
    item = same_field_swap.build(builder, paper)
    assert item.options[item.correct_index] == true
    for i, opt in enumerate(item.options):
        if i != item.correct_index:
            assert sum(a != b for a, b in zip(opt, true)) == 1

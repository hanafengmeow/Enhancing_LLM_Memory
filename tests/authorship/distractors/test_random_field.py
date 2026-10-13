"""random_field: three wrong options of random field authors, no overlap with the truth."""

from elm.authorship.distractors import random_field


def test_wrong_options_share_no_name_with_the_truth(builder, paper):
    item = random_field.build(builder, paper)
    assert item.options[item.correct_index] == paper["authors"] and not item.fell_back
    for i, opt in enumerate(item.options):
        if i != item.correct_index:
            assert len(opt) == len(paper["authors"]) and not set(opt) & set(paper["authors"])

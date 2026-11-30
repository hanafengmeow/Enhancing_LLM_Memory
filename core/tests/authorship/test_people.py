"""people.py: the prior matcher's level 1-4, either way round, its rescues included, level 5 not; rule A compares each
spelling with each person's first spelling only."""

from shared_core.authorship.people import assign_people, same_person


def test_the_matcher_decides_who_is_one_person():
    assert same_person("Teplov A", "Alexander Teplov") and same_person("Alexander Teplov", "Teplov A")  # surname first
    assert same_person("G. Horowitz", "Gary T. Horowitz")                       # level 4, surname + first initial
    assert not same_person("Peter Wurman", "Adam Wurman")                       # level 5, surname only: two people
    assert not same_person("Xiaoyan Zhang", "Yan Zhang")


def test_rule_a_numbers_people_in_the_order_written():
    assert assign_people(["Gary T. Horowitz", "Veronika Hubeny", "G. Horowitz", "Horowitz G", "V. E. Hubeny"]) == \
        [0, 1, 0, 0, 1]

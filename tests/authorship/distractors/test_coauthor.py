"""The coauthor wrong options (elm.authorship.distractors.coauthor): one position, the same in all three
wrong lists, never the first author and always among the 8 shown names; stand-ins are real co-authors who
are not authors of the paper (by surname + first initial), in Latin letters, distinct; seeded per paper."""

import random

from elm.authorship.distractors import COAUTHOR
from elm.authorship.distractors.coauthor import (NO_COAUTHORS, SEED_TEXT, SINGLE_AUTHOR, TOO_FEW, build, latin,
                                                 reversed_key, stand_ins)

TRUE = ["S. Bree", "S. Snoek", "J. Vliet", "W. Jonge"]


def co(name, aid, n=1):
    return {"author_id": aid, "name": name, "n_shared_papers": n}


COAUTHORS = [co("J. A. van der Vliet", "1", 9), co("W. de Jonge", "2", 8), co("G. Matteoli", "3", 7),
             co("A. Némethová", "4", 6), co("Т. Вашека", "5", 5), co("L. Costes", "6", 4), co("Arndt", "7", 3),
             co("G. Matteoli", "8", 2), co("Kevin Lee", "9", 1)]


def test_stand_ins_are_colleagues_who_are_not_authors_and_look_like_the_stored_names():
    pool = stand_ins(TRUE, COAUTHORS)
    assert [c["shown"] for c in pool] == ["G. Matteoli", "A. Némethová", "L. Costes", "K. Lee"]
    # "J. A. van der Vliet" and "W. de Jonge" are this paper's authors; Cyrillic, no first name and a
    # second "G. Matteoli" (same key) are left out
    assert latin("A. Némethová") and not latin("Т. Вашека") and COAUTHOR == "coauthor"


def test_a_stand_in_is_compared_by_the_name_the_question_shows():
    """DUP-C2: the stored "Sanghyun (Hugh) Kim" is shown "S. Kim" (key kim_s; its stored text keys hugh_s).
    A co-author "Sanghyun Kim" would show the same "S. Kim" in a wrong option, so it never stands in; a
    co-author "Hugh Sanders" ("H. Sanders") is someone else to the reader and may."""
    pool = stand_ins(["Sanghyun (Hugh) Kim", "B. Lee"], [co("Sanghyun Kim", "1"), co("Hugh Sanders", "2"),
                                                         co("Kim Sanghyun", "3")])
    assert [c["shown"] for c in pool] == ["H. Sanders"]            # "Kim Sanghyun" read the other way round is kim_s too
    assert reversed_key("Kim Sanghyun") == "kim_s"


def test_a_paper_author_written_the_other_way_round_never_stands_in():
    # Semantic Scholar writes the stored "X. Qiang" (surname Qiang) as "Qiang Xiao": its key "xiao_q"
    # differs, but read the other way round (first word = surname, last word's initial) it is "qiang_x"
    assert reversed_key("Qiang Xiao") == "qiang_x" and reversed_key("Hai-Na Lei") == "haina_l"
    assert reversed_key("Arndt") is None
    true = ["R. Zhu", "Q. Sun", "X. Qiang", "B. Zhou"]
    pool = stand_ins(true, [co("Qiang Xiao", "1"), co("Lei Haina", "2"), co("Xiao Qiang", "3"), co("Wei Hu", "4")])
    assert [c["shown"] for c in pool] == ["L. Haina", "W. Hu"]     # "Xiao Qiang" has the key qiang_x itself
    # a co-author whose reversed key belongs to nobody on the paper still stands in
    assert [c["shown"] for c in stand_ins(["A. Zeilinger"], [co("Anton Zeilinger", "1"), co("Zeilinger Anton", "2"),
                                                             co("Jian Pan", "3")])] == ["J. Pan"]


def test_one_position_is_replaced_in_all_three_wrong_lists():
    fields, reason = build("p1", TRUE, COAUTHORS, seed=7)
    assert reason == "" and fields["options"][0] == TRUE and len(fields["options"]) == 4
    pos = fields["swap_position"] - 1
    assert 1 <= pos <= 3 and fields["swapped_out"] == TRUE[pos]
    for opt, name in zip(fields["options"][1:], fields["swapped_in"]):
        assert opt[:pos] + opt[pos + 1:] == TRUE[:pos] + TRUE[pos + 1:] and opt[pos] == name   # only that position differs
    assert len(set(fields["swapped_in"])) == 3 and fields["n_stand_ins"] == 4
    assert fields["swapped_in_shared_papers"] == [{"G. Matteoli": 7, "A. Némethová": 6, "L. Costes": 4, "K. Lee": 1}[n]
                                                  for n in fields["swapped_in"]]
    assert build("p1", TRUE, COAUTHORS, seed=7) == (fields, "")              # seeded per paper: the same item again


def test_the_generator_is_seeded_by_the_seed_a_fixed_text_and_the_paper():
    # "<seed>:coauthor:<paper id>" drew data/prepared/mc_coauthor.jsonl; SEED_TEXT, not the registry name
    position = random.Random("7:coauthor:p1").randrange(1, len(TRUE))
    assert SEED_TEXT == "coauthor" and build("p1", TRUE, COAUTHORS, seed=7)[0]["swap_position"] == position + 1


def test_the_position_stays_among_the_shown_names():
    long_list = [f"A. Author{i}" for i in range(20)]
    positions = {build(f"p{i}", long_list, COAUTHORS, seed=0)[0]["swap_position"] for i in range(200)}
    assert positions <= set(range(2, 9)) and len(positions) > 3                # 2..8, never 1 or past the 8th name


def test_papers_without_an_item_say_why():
    assert build("p", TRUE, None, 0) == (None, NO_COAUTHORS)
    assert build("p", ["S. Bree"], COAUTHORS, 0) == (None, SINGLE_AUTHOR)
    assert build("p", TRUE, COAUTHORS[:4], 0) == (None, TOO_FEW)              # only Matteoli and Némethová can stand in

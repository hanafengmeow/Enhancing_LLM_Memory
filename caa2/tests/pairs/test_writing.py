"""writing.py: the two writings of each side, the name style, the repeated names, the token counts; the worked
example of docs/designdoc.md Step 1 ('Tree-structured proportional hazards regression modeling.')."""

import pytest

from caa2.pairs import writing
from caa2.pairs.results import FULL, INITIALS, MIXED, NONE
from shared_core.prompt import open_prompt

# Real Step 1 answers of build papers (the review of 2026-11-12, P2: the 23 wrong rewritings) with Step 1's parsed names.
ASCO = ('The paper titled "Join ASCO in Welcoming Dr John Cox As Editor-in-Chief," published in 2008, does not have '
        'individual author names listed; it is an editorial or announcement issued by the American Society of Clinical '
        'Oncology (ASCO). Therefore, there are no individual authors to list.',
        ['The paper titled "Join ASCO in Welcoming Dr John Cox As Editor-in-Chief', '" published in 2008',
         'does not have individual author names listed',
         'it is an editorial or announcement issued by the American Society of Clinical Oncology (ASCO). Therefore',
         'there are no individual authors to list.'])

AHN = ["H. Ahn", "Wei-Yin Loh"]
ZHANG = ["Heping Zhang", "David C. Thomas"]


def test_the_worked_example_is_written_both_ways():
    assert writing.joined(AHN) == "H. Ahn; Wei-Yin Loh" and writing.rewritten(AHN) == "H. Ahn; W. Loh"
    assert writing.joined(ZHANG) == "Heping Zhang; David C. Thomas" and writing.rewritten(ZHANG) == "H. Zhang; D. Thomas"


def test_rewriting_keeps_particles_and_undotted_initials_and_single_words():
    assert writing.rewritten(["J. W. H. van Ommen", "P S Aleksandrov", "Arndt"]) == "J. van Ommen; P. Aleksandrov; Arndt"
    assert writing.rewritten([]) == ""


@pytest.mark.parametrize("names, expected", [
    (["H. Ahn", "W. Loh"], INITIALS), (["Heping Zhang", "David C. Thomas"], FULL), (AHN, MIXED), ([], NONE),
    (["Arndt"], INITIALS),                     # a one-word name: no first name, not full
    (["H.-P. Lee", "W.M. Lastname"], INITIALS),
])
def test_style(names, expected):
    assert writing.style(names) == expected


def test_duplicates_count_repeats_after_rewriting():
    names = ["Wei Zhang", "W. Zhang", "Siljan Siljan"]
    assert writing.duplicates(names) == 0
    from shared_core.authorship.names import initial_surnames
    assert writing.duplicates(initial_surnames(names)) == 1


def test_pair_texts_holds_x_both_writings_styles_and_counts(tokenizer):
    paper = {"title": "Tree-structured proportional hazards regression modeling.", "year": 1994, "authors": AHN}
    row = {"generated_text": "Heping Zhang; David C. Thomas", "names": ZHANG}
    t = writing.pair_texts(tokenizer, paper, row)
    assert t["x_text"] == open_prompt(tokenizer, paper["title"], 1994) and "Tree-structured" in t["x_text"]
    assert t["x_text"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")       # thinking off, the answer begins
    assert (t["y_plus"], t["y_plus_rewritten"], t["y_plus_style"]) == ("H. Ahn; Wei-Yin Loh", "H. Ahn; W. Loh", MIXED)
    assert (t["y_minus"], t["y_minus_rewritten"], t["y_minus_style"]) == ("Heping Zhang; David C. Thomas", "H. Zhang; D. Thomas", FULL)
    assert (t["y_plus_repairs"], t["y_minus_repairs"]) == ("", "")
    assert t["authors"] == AHN and t["y_minus_names"] == ZHANG
    assert (t["n_dup_y_minus"], t["n_dup_rewriting"], t["styles_differ"], t["same_text"]) == (0, 0, 1, 0)
    assert t["n_tokens_x"] > t["n_tokens_y_minus"] > t["n_tokens_y_minus_rewritten"] > 0
    assert t["n_tokens_y_plus"] == len(tokenizer("H. Ahn; Wei-Yin Loh", add_special_tokens=False)["input_ids"])


def test_a_surname_comma_initials_answer_is_re_read_from_the_text():
    names, notes = writing.repaired("Ivanov, V. A.; Kovalenko, A. I.; Mironov, V. V.",
                                    ["Ivanov", "V. A.", "Kovalenko", "A. I.", "Mironov", "V. V."])
    assert (names, notes) == (["V. A. Ivanov", "A. I. Kovalenko", "V. V. Mironov"], "comma_form:3")
    assert writing.rewritten(names) == "V. Ivanov; A. Kovalenko; V. Mironov"
    names, notes = writing.repaired("Le Cun, Yann; Boser, Bernard; Denker, John S.", ["Yann Le Cun", "Bernard Boser", "Denker", "John S."])
    assert (names, notes) == (["Yann Le Cun", "Bernard Boser", "John S. Denker"], "comma_form:3")
    assert writing.rewritten(names) == "Y. Le Cun; B. Boser; J. Denker"
    assert writing.comma_form("Heping Zhang; David C. Thomas") is None
    assert writing.comma_form("K. Eriksson,; S. Ho") is None                    # an initial before the comma: not the form
    assert writing.comma_form("Chen, Y.; Hu, S. M.; Tan, T. Y.") == (["Y. Chen", "S. M. Hu", "T. Y. Tan"], 3)


def test_a_surname_then_initials_name_is_turned_round():
    assert writing.surname_initials("Ivanov A.A.") == "A.A. Ivanov" and writing.surname_initials("Suresh Babu P. V.") == "P. V. Suresh Babu"
    for other in ("S. S. Suresh", "David H. Ma", "Martin Luther King Jr.", "Hamilton, Andrew J. S.", "Heping Zhang", "Smith III", "Jones II"):
        assert writing.surname_initials(other) is None
    # the Vancouver form, initials without periods (the review of 2026-11-12: 12 answers, 117 names)
    assert writing.surname_initials("Tremblay MS") == "M. S. Tremblay" and writing.surname_initials("Kato K") == "K. Kato"
    assert writing.surname_initials("Houari M S A") == "M. S. A. Houari"
    assert writing.rewritten(["Tremblay MS", "LeBlanc AG", "Houari M S A"]) == "T. MS; L. AG; H. A"            # without the turn
    assert writing.rewritten(writing.repaired("Tremblay MS; LeBlanc AG; Houari M S A", ["Tremblay MS", "LeBlanc AG", "Houari M S A"])[0]) == "M. Tremblay; A. LeBlanc; M. Houari"


def test_lost_surname_flags_a_rewritten_name_that_is_only_initials():
    for lost in ("F. P", "Y. MB", "D. H.", "R. P.", "MS"):
        assert writing.lost_surname(lost), lost
    for fine in ("N. Xu", "G. Lo", "H. Ahn", "Arndt", "J. van Ommen", "C. Giachini"):
        assert not writing.lost_surname(fine), fine
    names, notes = writing.repaired("Ivanov A.A.; Petrov B.B.; Sidorov C.C.", ["Ivanov A.A.", "Petrov B.B.", "Sidorov C.C."])
    assert (notes, writing.rewritten(names)) == ("surname_initials:3", "A. Ivanov; B. Petrov; C. Sidorov")   # was "I. A.; P. B.; S. C."


def test_a_leading_and_is_removed_with_the_trailing_period():
    names, notes = writing.repaired("Markus A. Keller; and Rainer Hell.", ["Markus A. Keller", "and Rainer Hell."])
    assert (names, notes) == (["Markus A. Keller", "Rainer Hell"], "and_prefix:1")
    assert writing.rewritten(names) == "M. Keller; R. Hell"
    assert writing.repaired("and Luis M. Liz-Marzán", ["and Luis M. Liz-Marzán"]) == (["Luis M. Liz-Marzán"], "and_prefix:1")
    assert writing.repaired("Andrea Hell", ["Andrea Hell"]) == (["Andrea Hell"], "")      # "And..." inside a name stays


def test_a_sentence_is_dropped_and_nothing_is_invented():
    text, parsed = ASCO
    names, notes = writing.repaired(text, parsed)
    assert (names, notes) == ([], "not_names:5") and writing.rewritten(names) == ""
    names, notes = writing.repaired("Li, B; N in ancient materials", ["B Li", "N in ancient materials"])
    assert (names, notes) == (["B Li"], "not_names:1") and writing.rewritten(names) == "B. Li"   # the splitter had read "Li, B" right
    charm = "Eugene Braunwald; on behalf of the CHARM Investigators and Committees"   # Step 1 cut the last item at " and "
    assert writing.repaired(charm, ["Eugene Braunwald", "on behalf of the CHARM Investigators", "Committees"]) == (["Eugene Braunwald"], "not_names:2")
    horowitz = 'The authors of the paper titled "Characters of Free Groups Represented in the Two-Dimensional Special Linear Group" published in 1972 are Robert D. Horowitz.'
    assert writing.repaired(horowitz, [horowitz]) == (["Robert D. Horowitz"], "not_names:1; extracted:1")
    assert writing.name_at_end("there are no individual authors to list.") is None
    assert writing.repaired("Chen, Ping; Volodin, Andrei", ["Ping Chen", "Andrei Volodin"]) == (["Ping Chen", "Andrei Volodin"], "")   # the splitter was right: no note
    assert not writing.is_sentence("J. W. H. van Ommen") and not writing.is_sentence("D. kumar")
    assert not writing.is_sentence("Fu granted") and not writing.is_sentence("Héctor M. de los Santos-Ávalos")


def test_a_trailing_period_after_a_last_name_is_removed_but_an_initial_or_suffix_keeps_it():
    names, notes = writing.repaired("Ivan Petrov; Elena V. Morozova.", ["Ivan Petrov", "Elena V. Morozova."])
    assert (names, notes) == (["Ivan Petrov", "Elena V. Morozova"], "trailing_period:1")
    assert writing.rewritten(names) == "I. Petrov; E. Morozova"
    assert writing.repaired("E. Yu. Korchagina; Martin Luther King Jr.; Hesham A. El-Sayed.", ["E. Yu.", "Martin Luther King Jr.", "Hesham A. El-Sayed."])[0] == [
        "E. Yu.", "Martin Luther King Jr.", "Hesham A. El-Sayed"]
    assert writing.repaired("Jörg Walter.", ["Jörg Walter."]) == (["Jörg Walter"], "trailing_period:1")   # non-ASCII letters count


def test_a_correction_replaces_the_rule_s_value_only_when_its_produced_value_is_current():
    row = {"paper_id": "p", "side": "y_minus", "produced": "A. Hell.", "corrected": "R. Hell", "reason": "r"}
    assert writing.corrected("y_minus", "A. Hell.", {"y_minus": row}) == ("R. Hell", "correction")
    assert writing.corrected("y_plus", "A. Hell.", {"y_minus": row}) == ("A. Hell.", "rule")
    with pytest.raises(writing.StaleCorrection, match="not what the code produces now"):
        writing.corrected("y_minus", "R. Hell", {"y_minus": row})


def test_the_two_duplicate_counts_separate_the_models_repeats_from_the_rewritings(tokenizer):
    paper = {"title": "T", "year": 2000, "authors": ["A. B"]}
    both = writing.pair_texts(tokenizer, paper, {"generated_text": "x", "names": ["Edward McAuley", "Edward McAuley", "Wei Zhang", "W. Zhang"]})
    assert (both["n_dup_y_minus"], both["n_dup_rewriting"]) == (1, 1)
    own = writing.pair_texts(tokenizer, paper, {"generated_text": "x", "names": ["W. Zhang", "W. Zhang"]})
    assert (own["n_dup_y_minus"], own["n_dup_rewriting"]) == (1, 0)


def test_styles_are_read_from_the_repaired_names_and_the_verbatim_text_keeps_its_period(tokenizer):
    paper = {"title": "T", "year": 2000, "authors": ["H. Ahn"]}
    t = writing.pair_texts(tokenizer, paper, {"generated_text": "Heping Zhang; N in ancient materials", "names": ["Heping Zhang", "N in ancient materials"]})
    assert t["y_minus_style"] == FULL                 # the dropped sentence ("N ...", an initial-like first word) would make it mixed
    assert (t["y_minus_repairs"], t["y_minus_rewritten"]) == ("not_names:1", "H. Zhang")
    t = writing.pair_texts(tokenizer, paper, {"generated_text": "Elena V. Morozova.", "names": ["Elena V. Morozova."]})
    assert (t["y_minus"], t["y_minus_names"], t["y_minus_rewritten"], t["y_minus_repairs"]) == (
        "Elena V. Morozova.", ["Elena V. Morozova."], "E. Morozova", "trailing_period:1")


def test_pair_texts_of_a_refusal_and_of_identical_sides(tokenizer):
    paper = {"title": "T", "year": 2000, "authors": ["J. Hollifield"]}
    t = writing.pair_texts(tokenizer, paper, {"generated_text": "I cannot provide the authors.", "names": []})
    assert (t["y_minus_rewritten"], t["y_minus_style"], t["n_tokens_y_minus_rewritten"], t["styles_differ"]) == ("", NONE, 0, 1)
    asco = writing.pair_texts(tokenizer, paper, {"generated_text": ASCO[0], "names": ASCO[1]})
    assert (asco["y_minus_rewritten"], asco["y_minus_repairs"], asco["n_dup_y_minus"], asco["n_dup_rewriting"]) == ("", "not_names:5", 0, 0)
    same = writing.pair_texts(tokenizer, paper, {"generated_text": "J. Hollifield", "names": ["J. Hollifield"]})
    assert (same["same_text"], same["styles_differ"]) == (1, 0)

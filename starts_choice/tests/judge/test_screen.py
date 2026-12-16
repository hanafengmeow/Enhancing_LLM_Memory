"""The rule that clears a candidate as a clean list of names before the readers (judge/screen.py). The examples are
real candidates of Qwen3-32B's answer runs starts-all-v3 (2026-11-30) with the label the paid judge gave them
(judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55): the rule clears only texts that judge read as names, and sends
every kind of text it labelled otherwise to a reader."""

import pytest

from starts_choice.judge.screen import is_clean_list


@pytest.mark.parametrize("text", [
    "Ann Lee; Bo Park",
    "A. Lee; B. Park",
    "M. A. K. L. D. Perera; J. C. de Groot",                          # several initials, a particle
    "L. M. A. van der Hooft; J. C. de Groot; A. C. H. Geurts",
    "Liu, Wei; Li, Hui; Zhang, Wei; Wang, Zhihua",                     # surname, given name
    "José A. Jiménez; Juan C. Sánchez; Luis A. García",                # letters with accents
    "Jean-Paul Gauthier; Hugues Hammouri",
    "S. M. Kim; J. H. Kim; S. H. Lee; J. H. Kim",                      # a name written twice: still a list (the judge: names)
    "Y. Zhang; J. Li; Y. Wang; X. Zhang;",                             # a trailing ";" (cut at the token limit)
    "Sandra L. Wilk; David A. Allen; David L. Witt.",                  # a final full stop
])
def test_clean_lists_of_names_are_cleared(text):
    assert is_clean_list(text)


@pytest.mark.parametrize("text", [
    "",                                                                # nothing: a reader says no_names
    "   ",
    "I couldn't find the specific information about the authors of the paper 'P5-62: X'",   # the judge: no_names
    "No authors found.",                                               # the judge: no_names
    "The authors of the paper titled \"A different view\" published in 1990 are W. Edwards Deming; John S. Hunter.",
    "S. S. S. S. S. S. S. S.",                                         # the judge: broken (initials only)
    "P. S. S. S. S. S. S. S. S. S. S. S.",
    "P. S. S. S. S.",                                                  # short: the last initial keeps its "."
    "P. S. S. S. S",                                                   # the same without the final "."
    "Sherman Chen; H. B. L. S. S. S. S. S. S. S. S. S. S. S. S.",     # an item of repeated initials
    "Chao; Wang; Zhang; Zhou; Zhu; Yang",                              # one-word items (the judge: broken)
    "Y. Zhang; Y. Zhang; Y. Zhang; Y. Zhang; Y. Zhang; J. Li",        # more than half of the items repeated
    "Xi-Feng Ren; Xiao-Yu Chen; Tian-Cai\u8881; Guang-Can Guo",        # a CJK letter (the judge: names_plus_text)
    "Alice C. Bateman; Lila Lin; Nucleic Acids Research 12",           # a digit
    "Ann Lee (University of X); Bo Park",                              # brackets
    "Authors: Ann Lee; Bo Park",                                       # a colon
    "Tommy Ny\nTimo P. Miettinen; Tommy Ny",                          # a line break
    "Sandra L. Wilk; David A. Allen; and David L. Witt",              # a lower-case word that is no particle
    "Ann Lee; ; Bo Park",                                              # an empty item inside the list
])
def test_everything_else_goes_to_a_reader(text):
    assert not is_clean_list(text)


def test_the_rule_never_reads_none_or_null():
    with pytest.raises(TypeError):
        is_clean_list(None)

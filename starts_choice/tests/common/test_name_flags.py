"""The format flags of a list of names (common/name_flags.py), shared by the lists step (a list is flagged by its shown
names) and the people step (a non-shown member's spelling is flagged alone): what a plain name list does not hold."""

import pytest

from starts_choice.common.name_flags import flags_of
from starts_choice.lists.results import FLAG_MEANING


@pytest.mark.parametrize("names, flags", [
    (["Ann Lee", "Bo Park"], []), (["M. A. K. L. D. Perera", "Jean-Pierre O'Neil", "Søren Ørsted"], []),
    (["Zhang", "Wang"], ["one_token_name"]), (["Ferraresi", "M. T."], ["one_token_name", "initials_only_name"]),
    (["Ann Lee", "..."], ["one_token_name", "no_letter_name"]), (["Li, B"], ["comma_in_name"]),
    (["Ann Lee", "Nucleic Acids Research 2018"], ["digit"]),
    (["Reza Khani", "and"], ["one_token_name", "and_word"]), (["Ann Lee", "and 107 others"], ["and_word", "digit"]),
    (["M.ª Teresa Sánchez", "José M.º Ruiz"], []), (["David L. WoodⅢ"], ["digit"]), (["Janusz A. Przyby³a"], ["digit"]),
    (["Ann Lee (editor)", "**Bo Park**"], ["symbol"]), (["Ann Lee", "\u674e\u660e"], ["one_token_name", "non_latin"]),
    (["<NAME>"], ["one_token_name", "symbol"])])
def test_the_format_flags_report_what_a_plain_name_list_does_not_hold(names, flags):
    assert flags_of(names, False) == flags
    assert flags_of(names, True) == [*flags, "invisible_removed"]


def test_the_flags_are_those_of_the_lists_step_s_table_in_its_order():
    names = ["Zhang", "M. T.", "...", "Li, B", "and x", "Ann 1", "**Bo**", "\u674e\u660e"]
    assert flags_of(names, True) == list(FLAG_MEANING)

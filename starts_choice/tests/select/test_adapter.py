"""The adapter of design section 7.3: selected option numbers -> the answer text (the options' texts in option order,
joined by people.results.NAME_SEPARATOR), read back with the core's name reader. The number of names read must equal
the number selected (a dropped, split or merged name is refused, naming the paper and the option); a name read with
another text is recorded, never refused. The regression case is real: in people/2026-12-09_qwen3-32b_starts-all-v3c
"Daniel Král'" (a final apostrophe) is read as "Daniel Král" when it is the answer's last name."""

import pytest

from starts_choice.people.results import NAME_SEPARATOR
from starts_choice.select.adapter import read_back, serialise

KRAL = "Daniel Král'"


def options(*texts):
    """A paper's people options numbered from 1 in the order given (option, text, names)."""
    return [{"option": i, "text": t, "names": [t]} for i, t in enumerate(texts, start=1)]


def test_the_text_follows_the_option_order_with_the_people_joiner():
    opts = options("Ann Lee", "Bo Park", "Cy Diaz")
    assert NAME_SEPARATOR == "; "
    assert serialise(opts, [3, 1]) == "Ann Lee; Cy Diaz"                 # option order, not the order selected
    assert serialise(opts, [2]) == "Bo Park" and serialise(opts, []) == ""
    got = read_back("p1", opts, [3, 1])
    assert got == {"text": "Ann Lee; Cy Diaz", "names": ["Ann Lee", "Cy Diaz"], "changed": []}


def test_an_unknown_or_repeated_option_is_refused():
    opts = options("Ann Lee", "Bo Park")
    with pytest.raises(ValueError, match="3"):
        serialise(opts, [1, 3])
    with pytest.raises(ValueError, match="twice|more than once"):
        serialise(opts, [1, 1])


def test_a_final_apostrophe_on_the_last_name_is_recorded_not_refused():
    opts = options("Ann Lee", KRAL, "Bo Park")
    last = read_back("p9", opts, [1, 2])
    assert last["text"] == f"Ann Lee; {KRAL}" and last["names"] == ["Ann Lee", "Daniel Král"]
    assert last["changed"] == [{"paper_id": "p9", "candidate": 2, "raw": KRAL, "read": "Daniel Král"}]
    inside = read_back("p9", opts, [2, 3])                                  # not the last name: read as written
    assert inside["names"] == [KRAL, "Bo Park"] and inside["changed"] == []


def test_a_reversed_name_is_recorded_with_its_reading():
    got = read_back("p2", options("Lee, Ann", "Bo Park"), [1, 2])
    assert got["names"] == ["Ann Lee", "Bo Park"]
    assert got["changed"] == [{"paper_id": "p2", "candidate": 1, "raw": "Lee, Ann", "read": "Ann Lee"}]


@pytest.mark.parametrize("texts, selected, bad", [
    (("Ann Lee", "et al."), [1, 2], 2),                       # dropped: "et al." is no name
    (("Ann Lee", "None"), [1, 2], 2),                         # dropped: the word none is no name
    (("Ann Lee and Bo Park", "Cy Diaz"), [1, 2], 1),          # split: one option read as two names
    (("Lee, Ann", "Ann Lee"), [1, 2], 2),                     # merged: two options read as one name
])
def test_a_dropped_split_or_merged_name_is_refused_naming_paper_and_option(texts, selected, bad):
    with pytest.raises(ValueError, match=rf"paper p7.*option {bad}\b"):
        read_back("p7", options(*texts), selected)


def test_only_the_joined_answer_is_read():
    """Review fix (people/2026-12-16_mistral-small-3.2-24b_starts-all-v3, paper 6f1bb9e6ced289eb041c69ab22649df93564f4d0,
    options 73-75): such a spelling read alone is no name, but read in the joined answer it is one; the rule counts the
    joined answer's names only (design 7.3), so it is accepted there and refused only when the joined count differs."""
    odd = "William A. middle name unknown Little"
    got = read_back("p8", options("Ann Lee", odd, "Bo Park"), [1, 2, 3])
    assert got["names"] == ["Ann Lee", odd, "Bo Park"] and got["changed"] == []
    with pytest.raises(ValueError, match=r"paper p8.*option 2\b"):
        read_back("p8", options("Ann Lee", odd), [2])


def test_nothing_selected_is_the_empty_answer():
    assert read_back("p3", options("Ann Lee"), []) == {"text": "", "names": [], "changed": []}

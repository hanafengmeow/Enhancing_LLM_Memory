"""E6's names (recall_states/names.py): which answers are mixed, which names are true, made-up or left out (weak,
not in the text), where each name sits in the raw text (verbatim, or the ";"-chunk of a name the splitter rewrote,
bounded to the name's words plus 2), and the two facts of the data (surname counts, the first author's full first
name)."""

import pytest

from elm.stages.analysis.recall_states.names import (CHUNK, MADE_UP, MAX_EXTRA_CHUNK_WORDS, TRUE, VERBATIM, Name, char_spans,
                                                     first_author_full_name, is_mixed, labelled_names, surname_counts)

TRUE_AUTHORS = ["Ann Adams", "Bob Brown"]


def test_the_worked_example_true_made_up_and_weak():
    """true "Ann Adams; Bob Brown", answer "A. Adams; Xavier Xu; Brown": A. Adams is true (L4, position 1 of 3), Xavier Xu
    made-up (position 2), Brown weak (L5: in h and u, but neither kind here); both found verbatim."""
    text = "A. Adams; Xavier Xu; Brown"
    names, counts = labelled_names(TRUE_AUTHORS, text)
    assert counts == {"mixed": 1, "n_weak": 1, "n_not_in_text": 0}
    assert names == [Name(0, 1, 3, "A. Adams", TRUE, "Ann Adams", 0, 8, VERBATIM), Name(1, 2, 3, "Xavier Xu", MADE_UP, "", 10, 19, VERBATIM)]
    assert [text[n.char_start:n.char_end] for n in names] == ["A. Adams", "Xavier Xu"]


def test_an_answer_with_one_kind_only_is_not_mixed():
    for text in ("Ann Adams; Bob Brown", "Xavier Xu; Yara Yo", "", "I cannot provide the authors."):
        names, counts = labelled_names(TRUE_AUTHORS, text)
        assert names == [] and counts["mixed"] == 0, text
    assert not is_mixed({"pairs": [("a", "a")], "hallucinated": []}) and is_mixed({"pairs": [("a", "a")], "hallucinated": ["x"]})


def test_a_cut_answer_scores_as_the_panel_does_and_a_preamble_is_skipped():
    names, counts = labelled_names(TRUE_AUTHORS, "Xavier Xu; Ann Adams; Yara Yo", "length")   # the last name is not scored
    assert [(n.name, n.kind, n.position, n.n_names) for n in names] == [("Xavier Xu", MADE_UP, 1, 2), ("Ann Adams", TRUE, 2, 2)]
    text = "The authors are: Xavier Xu; Ann Adams"
    names, _ = labelled_names(TRUE_AUTHORS, text)
    assert [text[n.char_start:n.char_end] for n in names] == ["Xavier Xu", "Ann Adams"]
    assert names[0].char_start == len("The authors are: ")


def test_a_name_the_splitter_rewrote_is_found_as_its_chunk_and_one_absent_is_counted():
    text = "Adams, Ann; Xavier Xu"
    spans = char_spans(text, ["Ann Adams", "Xavier Xu"])
    assert spans == [(0, 10, CHUNK), (12, 21, VERBATIM)] and text[0:10] == "Adams, Ann"
    assert char_spans("A; B", ["A", "zzz", "B"]) == [(0, 1, VERBATIM), None, (3, 4, VERBATIM)]
    assert char_spans("A. Adams; A. Adams", ["A. Adams", "A. Adams"]) == [(0, 8, VERBATIM), (10, 18, VERBATIM)]    # the same text twice
    names, counts = labelled_names(TRUE_AUTHORS, text)
    assert [(n.name, n.kind, n.char_start, n.char_end, n.span_kind) for n in names] == [("Ann Adams", TRUE, 0, 10, CHUNK), ("Xavier Xu", MADE_UP, 12, 21, VERBATIM)]
    assert counts["n_not_in_text"] == 0


def test_a_chunk_is_bounded_to_the_names_words_plus_two():
    """A comma-only list the splitter re-paired is one ";"-chunk: the whole answer would become one name's span.
    The chunk may hold the name's words plus MAX_EXTRA_CHUNK_WORDS (2): a 3- or 4-word chunk is taken for a 2-word
    name, a 5-word one is not (the name counts as not in the text)."""
    assert MAX_EXTRA_CHUNK_WORDS == 2
    assert char_spans("Wheeler, Peter, Adams", ["Peter Wheeler"]) == [(0, 21, CHUNK)]                    # 3 words
    assert char_spans("Dr. Wheeler, Peter, of MIT", ["Peter Wheeler"]) == [None]                       # 5 words: not taken
    assert char_spans("Wheeler, Peter, Adams, Ann, Brown, Bob", ["Peter Wheeler", "Ann Adams"]) == [None, None]   # 6 words
    text = "Wheeler, Peter, Adams, Ann, Brown, Bob; Xavier Xu"       # the panel pairs the first chunk into 3 names
    names, counts = labelled_names(["Peter Wheeler", "Ann Adams"], text)
    assert counts == {"mixed": 1, "n_weak": 0, "n_not_in_text": 3}                                    # the 3 of the 6-word chunk
    assert [(n.name, n.kind, n.span_kind) for n in names] == [("Xavier Xu", MADE_UP, VERBATIM)]       # only the verbatim one remains


def test_a_name_written_twice_takes_one_pair_each_time():
    names, counts = labelled_names(TRUE_AUTHORS, "Ann Adams; Ann Adams; Xavier Xu")
    kinds = [n.kind for n in names]
    assert kinds.count(TRUE) == 1 and kinds.count(MADE_UP) == 2 and counts["n_weak"] == 0   # the matcher pairs the first only
    assert [n.position for n in names] == [1, 2, 3]


def test_surname_counts_and_the_first_author_flag():
    papers = [{"authors": ["Ann Adams", "Bob Brown"]}, {"authors": ["Cy Adams", "P. van Gelderen", ""]}, {"authors": []}]
    c = surname_counts(papers)
    assert c["adams"] == 2 and c["brown"] == 1 and c["gelderen"] == 1 and "" not in c
    assert first_author_full_name({"authors": ["Ann Adams"]}) == 1 and first_author_full_name({"authors": ["A. Adams"]}) == 0
    assert first_author_full_name({"authors": []}) == 0


@pytest.mark.parametrize("text", ["Ann Adams; Xavier Xu", "Ann Adams, Xavier Xu", "1. Ann Adams\n2. Xavier Xu"])
def test_the_panels_split_rules_give_the_same_two_names(text):
    names, counts = labelled_names(TRUE_AUTHORS, text)
    assert counts["mixed"] == 1 and [n.kind for n in names] == [TRUE, MADE_UP]
    assert [text[n.char_start:n.char_end] for n in names] == ["Ann Adams", "Xavier Xu"]

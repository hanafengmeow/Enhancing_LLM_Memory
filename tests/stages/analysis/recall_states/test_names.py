"""E6's names (recall_states/names.py): which answers are mixed, which names are true, made-up or left out (weak,
not in the text, labelled neither way), where each name sits in the raw text (verbatim, or the ";"-chunk of a name the
splitter rewrote, bounded to the name's words plus 2), and the facts of the data (surname counts over all papers and
over the papers other than a name's own, the first author's full first name). A name written twice: the panel's
labels here, the CPU part's relabel (labels.py) next to them."""

import pandas as pd
import pytest

from elm.stages.analysis.recall_states import names as names_module
from elm.stages.analysis.recall_states.labels import REPEAT, relabel
from elm.stages.analysis.recall_states.names import (CHUNK, MADE_UP, MAX_EXTRA_CHUNK_WORDS, TRUE, VERBATIM, Name, char_spans,
                                                     first_author_full_name, is_mixed, labelled_names, surname_count,
                                                     surname_counts)

TRUE_AUTHORS = ["Ann Adams", "Bob Brown"]


def test_the_worked_example_true_made_up_and_weak():
    """true "Ann Adams; Bob Brown", answer "A. Adams; Xavier Xu; Brown": A. Adams is true (L4, position 1 of 3), Xavier Xu
    made-up (position 2), Brown weak (L5: in h and u, but neither kind here); both found verbatim."""
    text = "A. Adams; Xavier Xu; Brown"
    names, counts = labelled_names(TRUE_AUTHORS, text)
    assert counts == {"mixed": 1, "n_weak": 1, "n_not_in_text": 0, "n_unlabelled": 0}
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
    assert counts == {"mixed": 1, "n_weak": 0, "n_not_in_text": 3, "n_unlabelled": 0}                 # the 3 of the 6-word chunk
    assert [(n.name, n.kind, n.span_kind) for n in names] == [("Xavier Xu", MADE_UP, VERBATIM)]       # only the verbatim one remains


def test_a_name_written_twice_is_paired_once_by_the_panel_and_relabelled_repeat():
    """The panel pairs each true author once, so the second "Ann Adams" is among its made-up names (this module keeps the
    panel's label). That name is not an invention: the CPU part relabels it ``repeat`` (labels.py) and leaves it out
    of every AUC; the invented Xavier Xu stays made-up."""
    text = "Ann Adams; Ann Adams; Xavier Xu"
    names, counts = labelled_names(TRUE_AUTHORS, text)
    assert [n.kind for n in names] == [TRUE, MADE_UP, MADE_UP] and counts["n_weak"] == 0   # the panel's labels
    assert [n.position for n in names] == [1, 2, 3]
    table = pd.DataFrame([{"paper_id": "p", "name_index": n.name_index, "name": n.name, "kind": n.kind, "panel_kind": n.kind,
                           "char_start": n.char_start} for n in names])
    papers = {"p": {"paper_id": "p", "authors": TRUE_AUTHORS}}
    relabelled, c = relabel(table, papers, {"p": {"generated_text": text, "finish_reason": "stop"}}, surname_counts(papers.values()))
    assert relabelled["kind"].tolist() == [TRUE, REPEAT, MADE_UP] and c["n_repeat"] == 1
    assert relabelled["panel_kind"].tolist() == [TRUE, MADE_UP, MADE_UP]                    # the panel's label is kept


def test_a_name_the_panel_labels_neither_way_is_counted_not_skipped(monkeypatch):
    """No silent skip: a name of the panel's list that is in no pair, not among the made-up names and in no weak pair
    (none expected: the names and the pairs come from one split) is counted in ``n_unlabelled``."""
    real = names_module.answer_matches

    def one_name_lost(*a, **k):
        mm = real(*a, **k)
        return {**mm, "hallucinated": [n for n in mm["hallucinated"] if n != "Yara Yo"]}
    monkeypatch.setattr(names_module, "answer_matches", one_name_lost)
    names, counts = labelled_names(TRUE_AUTHORS, "Ann Adams; Xavier Xu; Yara Yo")
    assert [n.name for n in names] == ["Ann Adams", "Xavier Xu"] and counts["n_unlabelled"] == 1


def test_surname_counts_and_the_first_author_flag():
    papers = [{"authors": ["Ann Adams", "Bob Brown"]}, {"authors": ["Cy Adams", "P. van Gelderen", ""]}, {"authors": []}]
    c = surname_counts(papers)
    assert c["adams"] == 2 and c["brown"] == 1 and c["gelderen"] == 1 and "" not in c
    # without the paper's own authors: a true name of paper 1 does not count itself (no label leak)
    assert surname_count("adams", papers[0]["authors"], c) == 1 and surname_count("brown", papers[0]["authors"], c) == 0
    assert surname_count("xu", papers[0]["authors"], c) == 0 and surname_count("", papers[0]["authors"], c) == 0
    with pytest.raises(ValueError, match="not taken over that paper"):
        surname_count("adams", ["Ann Adams", "Cy Adams", "Di Adams"], c)          # counts that left the paper out
    assert first_author_full_name({"authors": ["Ann Adams"]}) == 1 and first_author_full_name({"authors": ["A. Adams"]}) == 0
    assert first_author_full_name({"authors": []}) == 0


@pytest.mark.parametrize("text", ["Ann Adams; Xavier Xu", "Ann Adams, Xavier Xu", "1. Ann Adams\n2. Xavier Xu"])
def test_the_panels_split_rules_give_the_same_two_names(text):
    names, counts = labelled_names(TRUE_AUTHORS, text)
    assert counts["mixed"] == 1 and [n.kind for n in names] == [TRUE, MADE_UP]
    assert [text[n.char_start:n.char_end] for n in names] == ["Ann Adams", "Xavier Xu"]

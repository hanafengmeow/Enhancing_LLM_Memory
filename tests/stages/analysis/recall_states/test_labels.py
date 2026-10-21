"""E6's relabel of the stored names (recall_states/labels.py): the worked example (a repeated true author -> repeat, the
given-name half of a true author's "Surname, Given" -> split_half, an invention stays made-up), the first writing of an
author the panel paired later, the half of an invented person, the surname counts without the paper's own authors, a
relabel run twice, a table and answers that do not belong together, a missing paper, and a names table in the format
the GPU part of commit 57634c2 wrote (no ``panel_kind``) relabelled after load_states."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

from elm.stages.analysis.recall_states import measure  # noqa: E402
from elm.stages.analysis.recall_states.labels import (LEFT_OUT, PANEL_KIND, PROBED, REPEAT, SPLIT_HALF, is_repeat,  # noqa: E402
                                                      is_split_half, relabel)
from elm.stages.analysis.recall_states.names import MADE_UP, TRUE, labelled_names, surname_counts  # noqa: E402

AUTHORS = ["Ann Adams", "Bob Brown", "Cy Cole"]
TEXT = "Ann Adams; Xavier Xu; A. Adams; Cole, Cyrus T."
OTHER = {"paper_id": "q", "authors": ["Dan Adams", "Eve Xu"]}            # another paper: its authors are counted, not ours


def table_of(pid: str, authors: list[str], text: str, panel_kind: bool = True) -> pd.DataFrame:
    """The names table's columns relabel reads, as the GPU part stores them (``panel_kind`` = the panel's label)."""
    names, _ = labelled_names(authors, text)
    rows = [{"paper_id": pid, "name_index": n.name_index, "position": n.position, "name": n.name, "kind": n.kind,
             **({PANEL_KIND: n.kind} if panel_kind else {}), "true_author": n.true_author, "surname_count": 99,
             "char_start": n.char_start, "char_end": n.char_end} for n in names]
    return pd.DataFrame(rows)


def run(table: pd.DataFrame, text: str = TEXT, authors=AUTHORS, pid: str = "p"):
    papers = {pid: {"paper_id": pid, "authors": authors}, "q": OTHER}
    return relabel(table, papers, {pid: {"generated_text": text, "finish_reason": "stop"}}, surname_counts(papers.values()))


def test_the_worked_example():
    """Ann Adams true; Xavier Xu made-up; A. Adams made-up for the panel (Ann Adams is already paired) -> repeat; Cole is
    a weak pair (not in the table); Cyrus T. made-up for the panel -> split_half ("Cyrus T. Cole" pairs with Cy Cole)."""
    table = table_of("p", AUTHORS, TEXT)
    assert table["name"].tolist() == ["Ann Adams", "Xavier Xu", "A. Adams", "Cyrus T."]
    assert table[PANEL_KIND].tolist() == [TRUE, MADE_UP, MADE_UP, MADE_UP]
    out, counts = run(table)
    assert out["kind"].tolist() == [TRUE, MADE_UP, REPEAT, SPLIT_HALF] and counts == {"n_repeat": 1, "n_split_half": 1}
    assert out[PANEL_KIND].tolist() == table[PANEL_KIND].tolist() and out["name"].tolist() == table["name"].tolist()
    assert set(PROBED) == {TRUE, MADE_UP} and set(LEFT_OUT) == {REPEAT, SPLIT_HALF}
    # the surname counts: over the OTHER papers (Dan Adams, Eve Xu), never the paper's own authors
    assert out["surname_count"].tolist() == [1, 1, 1, 0]
    again, counts_again = run(out)                                       # relabelled twice: the same
    assert again.equals(out) and counts_again == counts
    assert table["kind"].tolist() == [TRUE, MADE_UP, MADE_UP, MADE_UP]   # the input is not changed


def test_the_first_writing_of_an_author_the_panel_paired_later_is_a_repeat_too():
    """"Ian Foster; Ian T. Foster": the panel pairs the closer second writing; the first is not an invention either."""
    text = "Ian Foster; Xavier Xu; Ian T. Foster"
    table = table_of("p", ["Ian T Foster"], text)
    assert table[PANEL_KIND].tolist() == [MADE_UP, MADE_UP, TRUE]
    out, counts = run(table, text, ["Ian T Foster"])
    assert out["kind"].tolist() == [REPEAT, MADE_UP, TRUE] and counts["n_repeat"] == 1


def test_the_half_of_an_invented_person_and_a_plain_comma_list_stay_made_up():
    """"Xu, Xavier Q.": "Xavier Q. Xu" pairs with no true author, so the rule does not catch it (README: it stays
    made-up); a comma list of full names is not a split ("Kaiming He, John Smith")."""
    text = "Xu, Xavier Q.; Ann Adams; Yara Yo"
    table = table_of("p", AUTHORS, text)
    assert table["name"].tolist() == ["Xu", "Xavier Q.", "Ann Adams", "Yara Yo"]
    out, counts = run(table, text)
    assert out["kind"].tolist() == [MADE_UP, MADE_UP, TRUE, MADE_UP] and counts == {"n_repeat": 0, "n_split_half": 0}
    assert not is_split_half("Kaiming He, John Smith", ["Kaiming He", "John Smith"], 1, 12, ["Kaiming He"])   # a comma list
    assert is_split_half("Adams, John", ["Adams", "John"], 1, 7, ["J. Adams"])
    assert not is_split_half("Adams; John", ["Adams", "John"], 1, 7, ["J. Adams"])           # a ";", not a comma
    assert not is_split_half("Adams, John", ["Adams", "John"], 0, 0, ["J. Adams"])           # the first name has no half before it
    assert not is_repeat("Ann Adams", set()) and is_repeat("A. Adams", {"Ann Adams"}) and not is_repeat("Xavier Xu", {"Ann Adams"})


def test_a_table_that_does_not_fit_the_answers_is_refused():
    table = table_of("p", AUTHORS, TEXT)
    with pytest.raises(ValueError, match="do not belong together"):
        run(table, "Ann Adams; Bob Brown; Xavier Xu")                    # another answer: name 1 differs
    with pytest.raises(ValueError, match="do not belong together"):
        run(table.assign(name_index=table["name_index"] + 10))           # an index the answer does not have
    with pytest.raises(ValueError, match="has no answer"):
        relabel(table, {"p": {"paper_id": "p", "authors": AUTHORS}}, {}, surname_counts([{"authors": AUTHORS}]))
    with pytest.raises(ValueError, match="has no paper"):
        relabel(table, {}, {"p": {"generated_text": TEXT}}, surname_counts([{"authors": AUTHORS}]))
    with pytest.raises(ValueError, match="panel kind"):
        run(table.assign(**{PANEL_KIND: "weak"}))
    empty, counts = run(table.iloc[:0])
    assert empty.empty and counts == {"n_repeat": 0, "n_split_half": 0}


def test_a_names_table_of_commit_57634c2_is_relabelled_on_resume(tmp_dir):
    """The GPU part of 2026-10-21 (commit 57634c2) wrote e6_names.csv without ``panel_kind`` (its ``kind`` was the
    panel's) and a surname count that included the paper's own authors: load_states adds ``panel_kind`` from ``kind``,
    and relabel sets ``kind`` and the surname count from the stored rows alone."""
    from elm.stages.analysis.results import E6_NAME_COLUMNS
    table = table_of("p", AUTHORS, TEXT, panel_kind=False)
    full = pd.DataFrame([{c: row.get(c, 0) for c in E6_NAME_COLUMNS if c != PANEL_KIND} for row in table.to_dict("records")])
    full["before_token"], full["first_token"], full["surname"] = ";", " X", ""
    assert PANEL_KIND not in full.columns
    n = len(full)
    tensors = {"hidden": torch.zeros(n, 3, 2, 4, dtype=torch.bfloat16), "attention": torch.zeros(n, 3, 2, 2, dtype=torch.bfloat16),
               "lens_rank": torch.ones(n, 2, dtype=torch.int32), "lens_logp": torch.zeros(n, 2), "entropy": torch.zeros(n, 2),
               "paper_ids": full["paper_id"].tolist(), "name_index": full["name_index"].tolist()}
    torch.save({"hidden": tensors["hidden"], "read_at": list(measure.READ_AT), "paper_ids": tensors["paper_ids"],
                "name_index": tensors["name_index"]}, tmp_dir / measure.HIDDEN_FILE)
    torch.save({**{k: tensors[k] for k in ("attention", "lens_rank", "lens_logp", "entropy")}, "read_at": list(measure.READ_AT),
                "paper_ids": tensors["paper_ids"], "name_index": tensors["name_index"]}, tmp_dir / measure.READOUTS_FILE)
    full.to_csv(tmp_dir / "e6_names.csv", index=False)
    loaded, _ = measure.load_states(tmp_dir)
    assert list(loaded.columns) == list(E6_NAME_COLUMNS) and loaded[PANEL_KIND].tolist() == loaded["kind"].tolist()
    out, counts = run(loaded)
    assert out["kind"].tolist() == [TRUE, MADE_UP, REPEAT, SPLIT_HALF] and counts == {"n_repeat": 1, "n_split_half": 1}
    assert out["surname_count"].tolist() == [1, 1, 1, 0]

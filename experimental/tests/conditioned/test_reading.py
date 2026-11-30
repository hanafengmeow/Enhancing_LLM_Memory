"""The identity read: counted per true author, so gains inside partly correct answers are seen (the Peng case: the
first author kept, three later authors recovered, no rescue from zero)."""

from experimental.conditioned.reading import identity_changes


def test_identities_inside_a_partly_correct_answer_are_counted():
    table = {
        "peng": {"map": {"true": {"Peng", "Li", "Wu", "Xu"}}, "constant": {"true": {"Peng"}}},
        "swap": {"map": {"true": {"Kim"}}, "constant": {"true": {"Lee"}}},
        "same": {"map": {"true": set()}, "constant": {"true": set()}},
    }
    totals, rows = identity_changes(table, ["peng", "swap", "same"], "map", "constant")
    assert totals == {"recovered_ids": 4, "lost_ids": 1, "papers_recovering": 2, "papers_losing": 1}
    assert [r["author"] for r in rows if r["paper_id"] == "peng"] == ["Li", "Wu", "Xu"]
    assert {(r["author"], r["change"]) for r in rows if r["paper_id"] == "swap"} == {("Kim", "recovered"), ("Lee", "lost")}
    rescued = sum(not table[p]["constant"]["true"] and bool(table[p]["map"]["true"]) for p in table)
    assert rescued == 0


def test_recall_and_jaccard_differ_when_only_made_up_names_fall():
    import importlib.util
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "scripts" / "conditioned" / "read.py"
    spec = importlib.util.spec_from_file_location("conditioned_read", f)
    read = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(read)
    before = read.with_rates({"m": 1, "u": 3, "h": 4})
    after = read.with_rates({"m": 1, "u": 3, "h": 0})
    assert before["recall"] == after["recall"] == 0.25
    assert (before["jaccard"], after["jaccard"]) == (1 / 8, 1 / 4)
    import pytest
    with pytest.raises(ValueError):
        read.with_rates({"m": 0, "u": 0, "h": 2})


def test_a_duplicated_true_author_counts_once_per_copy_in_the_identity_read():
    """Gemini audit SC-1: the true list holds "Wei Wang" twice. The answer naming both has M 2 and two identities; against
    an answer naming one, one identity is recovered, written as the author's string."""
    import importlib.util
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "scripts" / "conditioned" / "read.py"
    spec = importlib.util.spec_from_file_location("conditioned_read_twins", f)
    read = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(read)
    twins = ["Wei Wang", "Wei Wang", "Bo Li"]
    both, one = read.score(twins, "Wei Wang; Wei Wang", "stop"), read.score(twins, "Wei Wang", "stop")
    assert (both["m"], both["u"], len(both["true"])) == (2, 1, 2) and (one["m"], one["u"], len(one["true"])) == (1, 2, 1)
    assert read.names_of(both["true"]) == ["Wei Wang", "Wei Wang"]
    totals, rows = identity_changes({"p": {"a": both, "b": one}}, ["p"], "a", "b")
    assert (totals["recovered_ids"], totals["lost_ids"]) == (1, 0)
    assert [read.names_of([r["author"]])[0] for r in rows] == ["Wei Wang"]


def test_the_tables_write_a_duplicated_true_author_as_its_string_once_per_copy():
    """The two places of the read script that write true authors: the ``matched`` column of papers.csv and the
    ``author`` of identities.csv hold the author's string, never the (true author, copy) pair."""
    import importlib.util
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "scripts" / "conditioned" / "read.py"
    spec = importlib.util.spec_from_file_location("conditioned_read_tables", f)
    read = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(read)
    twins = ["Wei Wang", "Wei Wang", "Bo Li"]
    both = read.with_rates(read.score(twins, "Wei Wang; Wei Wang", "stop"))
    one = read.with_rates(read.score(twins, "Wei Wang", "stop"))
    paper = {"citation_bin": "0-2", "block_id": 7}
    row = read.paper_row({"paper_id": "p", "setting": "map", "n_tokens": 5, "push_norm": 1.5}, paper, both)
    assert row == {"paper_id": "p", "setting": "map", "citation_bin": "0-2", "block_id": 7, "m": 2, "m_strict": 2, "h": 0,
                   "u": 1, "names": 2, "recall": 2 / 3, "jaccard": 2 / 3, "matched": "Wei Wang; Wei Wang", "n_tokens": 5,
                   "push_norm": 1.5}
    summary, identities = read.summarize({"p": {"map": both, "constant": one}}, {"p": paper}, {"all": ["p"], "cold": ["p"]},
                                         50, 0, 0.95)
    assert identities == [{"comparison": "map - constant", "citation_bin": "0-2", "paper_id": "p", "author": "Wei Wang",
                           "change": "recovered"}]                                  # stratum all only, the string
    first = next(r for r in summary if r["comparison"] == "map - constant" and r["stratum"] == "all")
    assert (first["recovered_ids"], first["lost_ids"], first["d_m"]) == (1, 0, 1.0)

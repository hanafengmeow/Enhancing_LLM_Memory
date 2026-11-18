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

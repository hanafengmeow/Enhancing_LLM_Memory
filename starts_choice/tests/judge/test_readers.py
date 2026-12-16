"""The judge step read by Claude subagents instead of the paid judge (judge/readers.py, added 2026-12-16): the
batches it hands out (a paper never split, cleared candidates never sent), the checks on what a reader writes back,
the run it makes (the paid judge's verdict format, so the lists step reads it unchanged), and its refusals. The
candidates are the ``answered`` fixture's: six made-up papers, 4 candidates each; every one is a clean list of names
except p4's fourth, the empty text, which goes to a reader."""

import json

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.runs import RunConfigError, is_finished, read_run_card

from starts_choice.judge import readers
from starts_choice.judge.readers import (ReaderLabelsError, check_labels, plan_batches, run_export, run_import,
                                         verdict_rows)
from starts_choice.judge.results import LABELS, VERDICT_COLUMNS, load_verdicts

from fakes import IDS, read_rows

READERS = dict(description="test", step="judge", way="readers", model="qwen3-32b", tag="r", answer_tag="t", shards=2,
               papers=["papers_tune.jsonl"], reader_model="claude-haiku-5-5", prompt="judge_readers_v1.txt",
               batch_candidates=2)


@pytest.fixture
def readers_exp(tmp_path):
    def write(name="judge_readers_r.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**READERS, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


def write_labels(folder, batch, lines):
    (folder / f"labels_{batch:03d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")


# ── the batches ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_paper_is_never_split_and_a_batch_closes_once_it_holds_enough():
    to_read = {"a": [0, 1, 2], "b": [5], "c": [], "d": [0, 3], "e": [0, 1, 2, 3, 4]}
    got = plan_batches(["a", "b", "c", "d", "e"], to_read, batch_candidates=4)
    assert got == [[("a", 0), ("a", 1), ("a", 2), ("b", 5)],            # a (3) then b (1): 4, the batch is full
                   [("d", 0), ("d", 3), ("e", 0), ("e", 1), ("e", 2), ("e", 3), ("e", 4)]]   # e is not split
    assert plan_batches(["c"], {"c": []}, 4) == []                       # nothing to read: no batch


# ── the checks on a reader's labels ─────────────────────────────────────────────────────────────────────────────────

ITEMS = [{"item": 1, "paper_id": "p", "candidate": 0, "text": "The authors are: Ann Lee; Bo Park"},
         {"item": 2, "paper_id": "p", "candidate": 1, "text": "I could not find this paper."},
         {"item": 3, "paper_id": "p", "candidate": 2, "text": "P. S. S. S. S."}]
GOOD = [{"item": 1, "label": "names_plus_text", "names": ["Ann Lee", "Bo Park"]},
        {"item": 2, "label": "no_names", "names": None},
        {"item": 3, "label": "broken", "names": None}]


def test_good_labels_are_taken_as_written():
    got = check_labels(ITEMS, [json.dumps(x) for x in GOOD], "labels_001.jsonl")
    assert [(g["label"], g["names"]) for g in got] == [("names_plus_text", ["Ann Lee", "Bo Park"]), ("no_names", None),
                                                      ("broken", None)]
    assert got[0]["raw"] == json.dumps(GOOD[0])


@pytest.mark.parametrize("lines, message", [
    (GOOD[:2], "item 3 has no label"),
    ([*GOOD, GOOD[2]], "item 3 is labelled twice"),
    ([*GOOD, {"item": 4, "label": "names", "names": None}], "item 4 is not an item of the batch"),
    ([{**GOOD[0], "label": "authors"}, *GOOD[1:]], "unknown label 'authors'"),
    ([{**GOOD[0], "names": []}, *GOOD[1:]], "names_plus_text without names"),
    ([{**GOOD[0], "names": ["Ann Lee", "Cy Diaz"]}, *GOOD[1:]], "'Cy Diaz' is not in its text"),
    ([GOOD[0], {**GOOD[1], "names": ["Ann Lee"]}, GOOD[2]], "no_names with names"),
    ([GOOD[0], GOOD[1], {"item": 3, "label": "broken"}], "keys"),
    ([GOOD[0], GOOD[1], {**GOOD[2], "item": True}], "item True is not an item"),
    ([GOOD[0], GOOD[1], {**GOOD[2], "item": 3.0}], "item 3.0 is not an item"),
    ([GOOD[0], GOOD[1], {**GOOD[2], "item": [3]}], r"item \[3\] is not an item"),
    (["not json", *map(json.dumps, GOOD[1:])], "not a JSON line"),
])
def test_bad_labels_are_refused_and_nothing_is_guessed(lines, message):
    with pytest.raises(ReaderLabelsError, match=message):
        check_labels(ITEMS, [x if isinstance(x, str) else json.dumps(x) for x in lines], "labels_001.jsonl")


# ── the rows of the run ─────────────────────────────────────────────────────────────────────────────────────────────

def test_a_row_holds_every_candidate_in_order_with_its_source_and_the_counts():
    texts = {"p": ["Ann Lee; Bo Park", "The authors are: Ann Lee; Bo Park", "I could not find this paper.", "P. S. S. S. S."]}
    read = {("p", 1): {"label": "names_plus_text", "names": ["Ann Lee", "Bo Park"], "raw": "r1", "batch": 1, "item": 1},
            ("p", 2): {"label": "no_names", "names": None, "raw": "r2", "batch": 1, "item": 2},
            ("p", 3): {"label": "broken", "names": None, "raw": "r3", "batch": 1, "item": 3}}
    (row,) = verdict_rows(["p"], texts, read, "starts", "claude-haiku-5-5")
    assert list(row)[:len(VERDICT_COLUMNS)] == list(VERDICT_COLUMNS)
    assert row["labels"] == ["names", "names_plus_text", "no_names", "broken"]
    assert row["names"] == [None, ["Ann Lee", "Bo Park"], None, None]
    assert row["label_sources"] == ["rule", "reader", "reader", "reader"]
    assert (row["n_names"], row["n_names_plus_text"], row["n_no_names"], row["n_broken"], row["n_cleared"], row["n_read"]) == \
        (1, 1, 1, 1, 1, 3)
    assert row["judge_model"] == "claude-haiku-5-5" and row["source"] == "readers: batch_001" and row["attempts"] == 1
    assert json.loads(row["raw"]) == ["r1", "r2", "r3"]


def test_a_paper_whose_candidates_are_all_cleared_has_no_reader():
    (row,) = verdict_rows(["p"], {"p": ["Ann Lee", "Ann Lee; Bo Park"]}, {}, "starts", "m")
    assert row["labels"] == ["names", "names"] and row["source"] == "rule" and row["raw"] is None and row["n_read"] == 0


def test_a_text_the_rule_cannot_clear_must_have_been_read():
    with pytest.raises(ReaderLabelsError, match="p candidate 1"):
        verdict_rows(["p"], {"p": ["Ann Lee", "I could not find it."]}, {}, "starts", "m")


# ── the whole way: export, the readers, import, and the lists step reading the run ─────────────────────────────────

def test_export_then_labels_then_import_make_a_judge_run_the_lists_step_reads(answered, copy_root, readers_exp, lists_exp):
    from starts_choice.lists.pipeline import run_lists
    folder = run_export(readers_exp())
    manifest = json.loads((folder / "manifest.json").read_text())
    assert folder.name == "qwen3-32b_r" and manifest["counts"] == {"papers": 6, "candidates": 24, "cleared": 23, "to_read": 1,
                                                                   "batches": 1}
    (item,) = [json.loads(x) for x in (folder / "batch_001.jsonl").read_text().splitlines()]
    assert item == {"item": 1, "paper_id": "p4", "candidate": 3, "text": ""}            # no title, no true author
    with pytest.raises(ReaderLabelsError, match="labels_001.jsonl"):                    # the readers have not written
        run_import(readers_exp())
    write_labels(folder, 1, [{"item": 1, "label": "no_names", "names": None}])
    run = run_import(readers_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_r")
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "readers.jsonl.gz", "run.json", "verdicts.jsonl.gz"]
    rows = read_rows(run, "verdicts")
    assert [r["paper_id"] for r in rows] == IDS
    p4 = rows[3]
    assert p4["labels"] == ["names", "names", "names", "no_names"] and p4["label_sources"] == ["rule"] * 3 + ["reader"]
    assert p4["n_no_names"] == 1 and p4["source"] == "readers: batch_001"
    (r,) = read_rows(run, "readers")
    assert (r["paper_id"], r["candidate"], r["batch"], r["item"], r["label"]) == ("p4", 3, 1, 1, "no_names")
    card = read_run_card(run)
    s = card["settings"]
    assert (s["way"], s["rule"], s["reader_model"], s["limit"], s["pool"]) == ("readers", "screen_v1", "claude-haiku-5-5", None,
                                                                              "ordinary")
    assert card["written"] == {"judge": 6} and card["label_counts"] == {"names": 23, "no_names": 1}
    assert card["sources"] == {"rule": 23, "reader": 1} and len(card["upstream_runs"]) == 2
    assert set(load_verdicts(run)["verdicts"]) == set(IDS)
    lists = run_lists(lists_exp(judge_tag="r"))                                          # the next step, unchanged
    assert is_finished(lists) and read_run_card(lists)["settings"]["judge_run"].endswith("_qwen3-32b_r")
    assert run_import(readers_exp()) == run                                              # a complete run: nothing to do


def test_export_again_changes_nothing_and_other_settings_or_an_edited_batch_are_refused(answered, copy_root, readers_exp):
    folder = run_export(readers_exp())
    before = (folder / "batch_001.jsonl").read_bytes()
    assert run_export(readers_exp()) == folder and (folder / "batch_001.jsonl").read_bytes() == before
    with pytest.raises(RunConfigError, match="other settings"):
        run_export(readers_exp(batch_candidates=5))
    (folder / "batch_001.jsonl").write_text('{"item": 1, "paper_id": "p4", "candidate": 3, "text": "x"}\n')
    write_labels(folder, 1, [{"item": 1, "label": "no_names", "names": None}])
    with pytest.raises(ReaderLabelsError, match="batch_001.jsonl was changed"):
        run_import(readers_exp())


def test_limit_makes_a_smoke_folder_and_run(answered, copy_root, readers_exp):
    folder = run_export(readers_exp(), limit=4)
    assert folder.name == "qwen3-32b_r-smoke4" and json.loads((folder / "manifest.json").read_text())["counts"]["papers"] == 4
    write_labels(folder, 1, [{"item": 1, "label": "no_names", "names": None}])
    run = run_import(readers_exp(), limit=4)
    assert run.name.endswith("_qwen3-32b_r-smoke4") and read_run_card(run)["written"] == {"judge": 4}


@pytest.mark.parametrize("change, message", [
    (dict(way="paid"), "way"), (dict(step="lists"), "step"), (dict(batch_candidates=0), "batch_candidates"),
    (dict(prompt="nope.txt"), "prompt"), (dict(extra=1), "extra"),
])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(readers_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        readers.load_experiment(readers_exp(**change))


def test_a_missing_key_is_refused_and_the_paid_judge_refuses_this_file(readers_exp):
    from starts_choice.judge.pipeline import load_experiment as paid
    with pytest.raises(ConfigError, match="reader_model"):
        readers.load_experiment(readers_exp(drop=("reader_model",)))
    with pytest.raises(ConfigError):
        paid(readers_exp())
    assert set(LABELS) == {"names", "names_plus_text", "no_names", "broken"}


def test_a_rule_changed_after_the_export_is_refused_at_the_import(answered, copy_root, readers_exp, monkeypatch):
    folder = run_export(readers_exp())
    write_labels(folder, 1, [{"item": 1, "label": "no_names", "names": None}])
    real = readers.is_clean_list
    monkeypatch.setattr(readers, "is_clean_list", lambda t: real(t) and t != "Max Other")   # now leaves one more uncleared
    with pytest.raises(ReaderLabelsError, match="now leaves 1 candidate"):
        run_import(readers_exp())


def test_a_reader_s_names_plus_text_reaches_the_lists_step_with_the_names_it_read(answered, copy_root, readers_exp, lists_exp,
                                                                                    monkeypatch):
    from starts_choice.lists.pipeline import run_lists
    real = readers.is_clean_list
    monkeypatch.setattr(readers, "is_clean_list", lambda t: real(t) and t != "Ann Lee; Bo Park")   # p1's first: to a reader
    folder = run_export(readers_exp())
    items = [json.loads(x) for x in (folder / "batch_001.jsonl").read_text().splitlines()]
    assert [(i["paper_id"], i["candidate"]) for i in items] == [("p1", 0), ("p4", 3)]
    write_labels(folder, 1, [{"item": 1, "label": "names_plus_text", "names": ["Ann Lee"]},
                             {"item": 2, "label": "no_names", "names": None}])
    run = run_import(readers_exp())
    p1 = read_rows(run, "verdicts")[0]
    assert p1["labels"][0] == "names_plus_text" and p1["names"][0] == ["Ann Lee"] and p1["label_sources"][0] == "reader"
    lists = run_lists(lists_exp(judge_tag="r"))
    (c0,) = [c for c in read_rows(lists, "candidates") if c["paper_id"] == "p1" and c["candidate"] == 0]
    assert (c0["label"], c0["kept"], c0["used_text"]) == ("names_plus_text", True, "Ann Lee")    # the names read, not the text

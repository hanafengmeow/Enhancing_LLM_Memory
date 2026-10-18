"""Choosing the papers for steering and splitting them (elm.stages.split.pipeline), the plan v3 path from a label
run: parts per group, blocks, the checks of the label run, the card. The v1 path from a filter run: test_pipeline_v1.py;
the group fractions: test_fractions.py."""

import json

import pandas as pd
import pytest

from elm.common.config import ConfigError
from elm.common.files import sha256_file
from elm.common.runs import UpstreamError
from elm.stages.prepare.results import papers_file
from elm.stages.split import pipeline
from elm.stages.split.results import CARD_FILE, PART_COLUMNS, SPLIT_FILE


# ── from a label run (plan v3) ──────────────────────────────────────────────

def test_make_split_from_labels_gives_parts_and_blocks(toy_label_run):
    t = toy_label_run
    df, info = pipeline.make_split_from_labels(t.labels, t.authors, t.fractions, seed=42)
    assert tuple(df.columns) == PART_COLUMNS and df["paper_id"].is_unique and len(df) == 140   # notsure has no fractions here: left out
    assert set(df["group"]) == {"known", "recalled", "unknown"} and set(df["part"]) == {"build", "tune", "test"}
    assert list(df["citation_bin"].drop_duplicates()) == ["0-2", "257-512"]                    # config bin order
    s = df.set_index("paper_id")
    assert s.loc["t00", "block_id"] == s.loc["u00", "block_id"] and s.loc["t00", "part"] == s.loc["u00", "part"]
    assert s.loc["t01", "part"] == s.loc["g00", "part"] != "build"
    assert info["largest_block"] == {"block_id": 0, "size": 2, "n_blocks": 138} and info["n_no_part"] == {"notsure": 5}
    assert info["sizes"]["0-2"]["recalled"]["tune"] + info["sizes"]["0-2"]["recalled"]["test"] == 20
    assert info["sizes"]["257-512"]["known"] == {p: int((s.loc[s["citation_bin"] == "257-512"].query("group == 'known'")["part"] == p).sum())
                                                 for p in ("build", "tune", "test")}
    achieved = info["fractions_achieved"]["0-2"]["known"]                              # 40 known papers: quotas 20 / 4 / 16
    assert set(achieved) == {"build", "tune", "test"} and sum(achieved.values()) == pytest.approx(1)
    assert achieved == pytest.approx({"build": 0.5, "tune": 0.1, "test": 0.4})
    assert set(info["fractions_achieved"]["257-512"]["recalled"]) == {"tune", "test"}       # every part of the group's fractions
    # the leakage share, recomputed by hand: test papers sharing surname + initial (any field) with a build paper
    from elm.authorship.names import author_keys
    build = set().union(*(author_keys(t.authors[p]) for p in s.index[s["part"] == "build"]))
    tests = s.index[s["part"] == "test"]
    assert info["leakage_share"] == pytest.approx(sum(bool(author_keys(t.authors[p]) & build) for p in tests) / len(tests))
    assert info["leakage_share_negatives"] is None                                  # no false lists given: unknown
    assert pipeline.make_split_from_labels(t.labels, t.authors, t.fractions, seed=42)[0].equals(df)
    # with the false lists: the test papers whose authors are named in a build paper's false lists (c05, M. Costa)
    df2, info2 = pipeline.make_split_from_labels(t.labels, t.authors, t.fractions, seed=42, false_lists=t.false_lists)
    assert df2.equals(df) and info2["leakage_share"] == info["leakage_share"]
    expected = (1 if s.loc["c05", "part"] == "test" else 0) / len(tests)
    assert info2["leakage_share_negatives"] == pytest.approx(expected)
    assert pipeline.make_split_from_labels(t.labels, t.authors, t.fractions, seed=42, false_lists={})[1]["leakage_share_negatives"] == 0.0
    only = pipeline.make_split_from_labels(t.labels, t.authors, t.fractions, seed=42, bins=["0-2"])[0]
    assert set(only["citation_bin"]) == {"0-2"}
    with pytest.raises(KeyError, match="no authors"):
        pipeline.make_split_from_labels(t.labels, {}, t.fractions, seed=42)


def test_every_group_with_fractions_gets_its_parts_and_notsure_can_join_build(toy_label_run):
    """The design of 2026-10-18 (docs/experiment_design.md step 3): notsure is split like known, recalled gets a build
    share; a group without fractions (here unknown) has no part and is counted in n_no_part."""
    t = toy_label_run
    fractions = {"known": {"build": 0.5, "tune": 0.1, "test": 0.4}, "notsure": {"build": 0.5, "tune": 0.1, "test": 0.4},
                 "recalled": {"build": 0.5, "tune": 0.25, "test": 0.25}}
    df, info = pipeline.make_split_from_labels(t.labels, t.authors, fractions, seed=42)
    assert set(df["group"]) == {"known", "notsure", "recalled"} and info["n_no_part"] == {"unknown": 20}
    notsure = df[df["group"] == "notsure"]
    assert len(notsure) == 5 and set(notsure["part"]) <= {"build", "tune", "test"}
    assert info["sizes"]["0-2"]["notsure"] == {p: int((notsure["part"] == p).sum()) for p in ("build", "tune", "test") if (notsure["part"] == p).any()}
    assert (df[df["group"] == "recalled"]["part"] == "build").any()          # recalled may now be in build
    s = df.set_index("paper_id")
    assert s.loc["t01", "part"] == s.loc["g00", "part"]                       # a block of known + recalled stays together


def test_the_negatives_leakage_compares_the_names_as_shown(toy_label_run):
    """DUP-C2: the test paper c02 stores "Mario (Max) Costa", shown "M. Costa" (key costa_m; its stored text
    keys max_m). Every build paper's false lists show "M. Costa", so c02 leaks as a negative; the stored-text
    key missed it. c05 gets a name of nobody, so c02 is the only leak and the blocks stay as they were."""
    t = toy_label_run
    authors = {**t.authors, "c05": ["Q. Uniqueown"], "c02": ["Mario (Max) Costa"]}
    df, info = pipeline.make_split_from_labels(t.labels, authors, t.fractions, seed=42, false_lists=t.false_lists)
    s = df.set_index("paper_id")
    assert s.loc["c02", "part"] == "test"
    assert info["leakage_share_negatives"] == pytest.approx(1 / int((s["part"] == "test").sum()))


def test_make_from_a_label_run_writes_the_split_and_its_card(toy_label_run, capsys):
    t = toy_label_run
    out = pipeline.make("v2toy", out_dir=t.dir / "v2toy", label_run=str(t.run), authors=t.authors, false_lists=t.false_lists)
    df = pd.read_csv(out / SPLIT_FILE, dtype={"paper_id": str})
    assert tuple(df.columns) == PART_COLUMNS and len(df) == 145          # base.yaml gives notsure parts too: all 145 papers
    card = json.loads((out / CARD_FILE).read_text(encoding="utf-8"))
    assert card["source_run"] == card["label_run"] == str(t.run) and card["block_key"] == "surname_initial_field"
    assert card["allow_failed_checks"] is False and 0 <= card["leakage_share_negatives"] <= 1
    assert card["fractions"] == pipeline.check_group_fractions(pipeline.split_section()["group_fractions"])   # base.yaml's
    assert card["fractions"]["notsure"] == card["fractions"]["known"] == {"build": 0.5, "tune": 0.1, "test": 0.4}
    assert card["fractions"]["recalled"] == {"build": 0.5, "tune": 0.25, "test": 0.25}
    assert card["fractions"]["unknown"] == {"tune": 0.5, "test": 0.5} and card["n_no_part"] == {}
    assert card["bins"] == "all" and card["seed"] == 42 and set(card["group_rule"]) == {"known", "recalled", "unknown", "notsure"}
    assert card["counts"] == {p: int((df["part"] == p).sum()) for p in ("build", "tune", "test")}
    assert card["largest_block"]["size"] == 3 and 0 <= card["leakage_share"] <= 1 and len(card["split_sha256"]) == 64
    s = df.set_index("paper_id")                                  # the block of 3: t00, u00 and the notsure x0 ("Y. Wang")
    assert s.loc["x0", "block_id"] == s.loc["t00", "block_id"] == s.loc["u00", "block_id"] and s.loc["x0", "part"] == s.loc["t00", "part"]
    assert card["fractions_achieved"]["0-2"]["known"] == pytest.approx({"build": 0.5, "tune": 0.1, "test": 0.4})
    assert card["fractions_achieved"]["257-512"]["unknown"] == pytest.approx({"tune": 0.5, "test": 0.5})
    # the label run behind it (LAB-I1, LAB-I2): its floor check, the papers file, the override flag (not given)
    assert card["floor_check"]["exceeded"] is False and card["allow_failed_floor_check"] is False
    assert card["papers_sha256"] == sha256_file(papers_file()) and card["min_test_known"] == 350
    # the known test papers under both group columns (LAB-M8): 16 + 16 under group; the toy is far below 350: a note
    tests = (df["group"] == "known") & (df["part"] == "test")
    assert card["test_known"]["group"] == card["n_test_known"] == int(tests.sum()) == 32
    assert set(card["test_known"]) == {"group", "group_tight"} and card["test_known"]["group_tight"] <= 32
    assert card["test_known_note"].startswith("fewer than 350 known test papers under group (32)")
    printed = capsys.readouterr().out
    assert "largest block 3 papers" in printed and "NOTE: fewer than 350 known test papers" in printed
    with pytest.raises(UpstreamError, match="does not exist"):
        pipeline.make("v2bad", out_dir=t.dir / "v2bad", label_run=str(t.dir / "no_such_run"), authors=t.authors)
    assert not (t.dir / "v2bad" / SPLIT_FILE).exists()
    # without mc_team.jsonl the negatives share is unknown (null), not a number
    out = pipeline.make("v2none", out_dir=t.dir / "v2none", label_run=str(t.run), authors=t.authors, false_lists=None)
    assert json.loads((out / CARD_FILE).read_text(encoding="utf-8"))["leakage_share_negatives"] is None


def test_a_label_run_that_failed_its_checks_is_refused_unless_allowed(toy_label_run, capsys):
    t = toy_label_run
    card = json.loads((t.run / "run.json").read_text(encoding="utf-8"))
    (t.run / "run.json").write_text(json.dumps({**card, "checks_passed": False}), encoding="utf-8")
    with pytest.raises(UpstreamError, match="did not pass its checks"):
        pipeline.make("v2fail", out_dir=t.dir / "v2fail", label_run=str(t.run), authors=t.authors, false_lists=None)
    assert not (t.dir / "v2fail").exists()
    out = pipeline.make("v2fail", out_dir=t.dir / "v2fail", label_run=str(t.run), authors=t.authors, false_lists=None,
                        allow_failed_checks=True)
    assert json.loads((out / CARD_FILE).read_text(encoding="utf-8"))["allow_failed_checks"] is True
    assert "suspect labels" in capsys.readouterr().out
    del card["checks_passed"]                                                   # a run without the field: refused too
    (t.run / "run.json").write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(UpstreamError, match="no checks_passed"):
        pipeline.make("v2old", out_dir=t.dir / "v2old", label_run=str(t.run), authors=t.authors, false_lists=None)


def test_a_split_from_the_tightened_labels_takes_group_tight(toy_label_run):
    """``--group-column group_tight`` (plan v3 1.4 and 9b): the groups come from the tightened rule's column,
    so the three known papers it does not pass (t03, t04, u03) are notsure there, and base.yaml splits notsure too;
    the card records ``group_column``; the default stays ``group``; another column name, or a label run without
    the column, stops the run."""
    t = toy_label_run
    out = pipeline.make("v2tight", out_dir=t.dir / "v2tight", label_run=str(t.run), authors=t.authors, false_lists=None,
                        group_column="group_tight")
    df = pd.read_csv(out / SPLIT_FILE, dtype={"paper_id": str})
    card = json.loads((out / CARD_FILE).read_text(encoding="utf-8"))
    assert card["group_column"] == "group_tight" and len(df) == 145 and card["n_no_part"] == {}
    assert set(df.loc[df["paper_id"].isin(["t03", "t04", "u03"]), "group"]) == {"notsure"}
    assert int((df["group"] == "notsure").sum()) == 8 and set(df["group"]) == {"known", "notsure", "recalled", "unknown"}
    assert card["counts"] == {p: int((df["part"] == p).sum()) for p in ("build", "tune", "test")}
    plain = pipeline.make("v2plain", out_dir=t.dir / "v2plain", label_run=str(t.run), authors=t.authors, false_lists=None)
    assert json.loads((plain / CARD_FILE).read_text(encoding="utf-8"))["group_column"] == "group"
    assert len(pd.read_csv(plain / SPLIT_FILE)) == 145
    with pytest.raises(ConfigError, match="group_column"):
        pipeline.make("v2bad", out_dir=t.dir / "v2badcol", label_run=str(t.run), authors=t.authors, false_lists=None,
                      group_column="group_loose")
    with pytest.raises(KeyError, match="no column"):
        pipeline.make_split_from_labels(t.labels.drop(columns=["group_tight"]), t.authors, t.fractions, seed=42,
                                        group_column="group_tight")


def test_the_floor_check_of_the_label_run_feeds_the_split(toy_label_run, capsys):
    """LAB-I1 (plan v3 1.4 and 9b): the label run's floor bin passes 14% under the plain rule (maximum 10%), 6%
    under the tightened one. --group-column group is refused and nothing is written; with
    --allow-failed-floor-check it is split and the card says so; group_tight needs no flag. With 12% tightened too,
    group_tight is refused as well. The card copies the floor check either way."""
    t = toy_label_run
    floor = {**t.write_card(t.run)["checks"]["floor"], "pass_rate": 0.14, "exceeded": True, "pass_rate_tight": 0.06}
    t.write_card(t.run, checks={"floor": floor})
    with pytest.raises(UpstreamError, match="split with --group-column group_tight"):
        pipeline.make("v2floor", out_dir=t.dir / "v2floor", label_run=str(t.run), authors=t.authors, false_lists=None)
    assert not (t.dir / "v2floor").exists()
    out = pipeline.make("v2floor", out_dir=t.dir / "v2floor", label_run=str(t.run), authors=t.authors, false_lists=None,
                        allow_failed_floor_check=True)
    card = json.loads((out / CARD_FILE).read_text(encoding="utf-8"))
    assert card["allow_failed_floor_check"] is True and card["floor_check"] == floor and card["group_column"] == "group"
    assert "--allow-failed-floor-check given" in capsys.readouterr().out
    tight = pipeline.make("v2floor_t", out_dir=t.dir / "v2floor_t", label_run=str(t.run), authors=t.authors, false_lists=None,
                          group_column="group_tight")
    assert json.loads((tight / CARD_FILE).read_text(encoding="utf-8"))["allow_failed_floor_check"] is False
    t.write_card(t.run, checks={"floor": {**floor, "pass_rate_tight": 0.12, "exceeded_tight": True}})
    with pytest.raises(UpstreamError, match="even the tightened labels"):
        pipeline.make("v2floor_t2", out_dir=t.dir / "v2floor_t2", label_run=str(t.run), authors=t.authors, false_lists=None,
                      group_column="group_tight")


def test_a_label_run_of_another_papers_file_is_refused(toy_label_run):
    """LAB-I2: the labels came from one papers_9108.csv, the blocks would come from another: refused, no override."""
    t = toy_label_run
    t.write_card(t.run, settings={"papers_sha256": "0" * 64})
    with pytest.raises(UpstreamError, match="two papers files"):
        pipeline.make("v2p", out_dir=t.dir / "v2p", label_run=str(t.run), authors=t.authors, false_lists=None,
                      allow_failed_checks=True, allow_failed_floor_check=True)


def test_the_negatives_leakage_reads_the_names_the_question_showed(monkeypatch):
    """LAB-M11 (plan v3 section 3): a false list of 9 names is shown as 8 names and "et al.", so its 9th name was
    never seen and is no leak; load_false_lists keeps the first 8 (names.scored_names)."""
    nine = [f"N. Name{i}" for i in range(9)]
    monkeypatch.setattr(pipeline, "load_mc_team", lambda: {"p": {"options": [["T. True"], nine, ["A. One"], ["B. Two"]]}})
    assert pipeline.load_false_lists() == {"p": [nine[:8], ["A. One"], ["B. Two"]]}


def test_the_split_section_is_checked_and_the_label_bins_come_from_it(toy_label_run, monkeypatch):
    """CFG-I9: base.yaml split holds the keys of both paths, each read; a misspelt or missing key stops the run, and
    the bins of a label-run split come from split.label_bins (no hard-coded "all")."""
    t = toy_label_run
    full = pipeline.load_config()
    monkeypatch.setattr(pipeline, "load_config", lambda: {**full, "split": {**full["split"], "label_bin": "all"}})
    with pytest.raises(ConfigError, match=r"unknown keys \['label_bin'\]"):
        pipeline.label_split_settings(str(t.run))
    split = {k: v for k, v in full["split"].items() if k != "n_unknown"}
    monkeypatch.setattr(pipeline, "load_config", lambda: {**full, "split": split})
    with pytest.raises(ConfigError, match="split.n_unknown"):
        pipeline.split_settings()
    monkeypatch.setattr(pipeline, "load_config", lambda: {**full, "split": {**full["split"], "label_bins": ["0-2"]}})
    out = pipeline.make("v2bins", out_dir=t.dir / "v2bins", label_run=str(t.run), authors=t.authors, false_lists=None)
    card = json.loads((out / CARD_FILE).read_text(encoding="utf-8"))
    assert card["bins"] == ["0-2"] and set(pd.read_csv(out / SPLIT_FILE)["citation_bin"]) == {"0-2"}

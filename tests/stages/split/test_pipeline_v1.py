"""The v1 path of the split (elm.stages.split.pipeline, from a filter run): stratified, seeded, and split v1 rebuilt
byte for byte from its card."""

import json

import pandas as pd
import pytest

from elm.stages.split import pipeline, results
from elm.stages.split.results import CARD_FILE, SPLIT_FILE, summary


def _groups():
    rows = []
    for b, n in [("257-512", 40), ("513-1024", 30), ("0-2", 50)]:
        for i in range(n):
            rows.append({"paper_id": f"{b}-{i}", "citation_bin": b,
                         "group_strict": "knows_but_cant_say" if i % 2 == 0 else "does_not_know",
                         "group": "knows_and_says" if i % 10 == 1 else ("knows_but_cant_say" if i % 2 == 0 else "does_not_know")})
    return pd.DataFrame(rows)


def test_stratified_split_is_deterministic_and_stratified():
    ids = {"a": [f"a{i}" for i in range(20)], "b": [f"b{i}" for i in range(10)]}
    fr = {"build": 0.5, "tune": 0.1, "test": 0.4}
    s1, s2 = pipeline.stratified_split(ids, fr, 42), pipeline.stratified_split(ids, fr, 42)
    assert s1 == s2
    assert s1 != pipeline.stratified_split(ids, fr, 7)
    counts = pd.Series(s1).groupby(lambda pid: pid[0]).value_counts()
    assert counts[("a", "build")] == 10 and counts[("a", "tune")] == 2 and counts[("a", "test")] == 8
    assert counts[("b", "build")] == 5 and counts[("b", "tune")] == 1 and counts[("b", "test")] == 4


def test_make_split_uses_bins_and_groups():
    df = pipeline.make_split(_groups(), bins=["257-512", "513-1024"], fractions={"build": 0.5, "tune": 0.1, "test": 0.4},
                             seed=42, group="knows_but_cant_say", n_unknown=5)
    assert set(df["bin"]) == {"257-512", "513-1024"}            # the 0-2 bin is excluded
    assert df["paper_id"].is_unique
    s = df["split"].value_counts()
    assert s["build"] + s["tune"] + s["test"] == 35              # 20 + 15 strict kbcs papers
    assert s["unknown"] == 5 and s["already_right"] == 7          # knows_and_says in those bins
    assert df.equals(pipeline.make_split(_groups(), bins=["257-512", "513-1024"], fractions={"build": 0.5, "tune": 0.1, "test": 0.4},
                                         seed=42, group="knows_but_cant_say", n_unknown=5))
    assert "0-2" in set(pipeline.make_split(_groups(), bins="all", fractions={"build": 0.5, "tune": 0.1, "test": 0.4},
                                            seed=42, group="knows_but_cant_say", n_unknown=5)["bin"])


@pytest.mark.real_data
def test_real_source_run_split_if_present():
    try:
        groups = pipeline.source_groups()
    except FileNotFoundError:
        pytest.skip("filter source run not present")
    df = pipeline.make_split(groups)
    assert set(df["bin"]) == {"257-512", "513-1024", "1025-2048", "2049-4096"}
    s = df["split"].value_counts()
    assert s["build"] > s["test"] > s["tune"] and s["unknown"] == 300
    assert summary(df).shape[0] == 4


def test_write_split_writes_the_file_and_its_card(tmp_dir):
    df = pipeline.make_split(_groups(), bins=["257-512"], fractions={"build": 0.5, "tune": 0.1, "test": 0.4},
                             seed=42, group="knows_but_cant_say", n_unknown=3)
    settings = {"source_run": "filter/x", "bins": ["257-512"], "group": "knows_but_cant_say",
                "fractions": {"build": 0.5, "tune": 0.1, "test": 0.4}, "seed": 42, "n_unknown": 3}
    out = pipeline.write_split(df, "t1", settings, out_dir=tmp_dir / "t1", created="2026-10-08")
    assert pd.read_csv(out / SPLIT_FILE, dtype={"paper_id": str}).equals(df)
    card = json.loads((out / CARD_FILE).read_text(encoding="utf-8"))
    assert card["name"] == "t1" and card["source_run"] == "filter/x" and card["seed"] == 42
    assert card["counts"] == {"build": 10, "tune": 2, "test": 8, "already_right": 4, "unknown": 3}
    assert set(card["group_rule"]) == {"build, tune, test", "already_right", "unknown"} and len(card["split_sha256"]) == 64


def test_make_never_overwrites_a_split(tmp_dir):
    (tmp_dir / "v9").mkdir()
    (tmp_dir / "v9" / SPLIT_FILE).write_text("paper_id,bin,split\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen"):
        pipeline.make("v9", out_dir=tmp_dir / "v9")
    with pytest.raises(SystemExit, match="frozen"):
        pipeline.make("v9", out_dir=tmp_dir / "v9", label_run="label/x")


@pytest.mark.real_data
@pytest.mark.skipif(not results.split_file("v1").exists(), reason="split v1 is not on this machine")
def test_split_v1_rebuilds_byte_for_byte_from_its_card(tmp_dir):
    card = results.load_card("v1")
    try:
        groups = pipeline.source_groups(card["source_run"])
    except FileNotFoundError:
        pytest.skip("the source run of split v1 is not on this machine")
    df = pipeline.make_split(groups, bins=card["bins"], fractions=card["fractions"], seed=card["seed"],
                             group=card["group"], n_unknown=card["n_unknown"])
    out = pipeline.write_split(df, "v1", {k: card[k] for k in ("source_run", "bins", "group", "fractions", "seed", "n_unknown")},
                               out_dir=tmp_dir / "v1", created=card["created"])
    assert (out / SPLIT_FILE).read_bytes() == results.split_file("v1").read_bytes()
    assert json.loads((out / CARD_FILE).read_text(encoding="utf-8"))["split_sha256"] == card["split_sha256"]

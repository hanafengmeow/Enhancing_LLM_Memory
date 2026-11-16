"""pipeline.py: a pairs run writes one row per selected paper with exactly PAIR_COLUMNS and the summary; the paper
selection by parts and groups; every refusal (keys, parts, groups, a paper without a Step 1 row, a paper twice)."""

import json

import pandas as pd
import pytest
from shared_core.common.config import ConfigError, path
from shared_core.common.files import read_jsonl
from shared_core.common.runs import RunConfigError, read_run_card
from shared_core.llm.loading import model_identity, weights_revision

from caa2.pairs import pipeline
from caa2.pairs.pipeline import EXPERIMENTS_DIR, load_experiment, select_papers, summarize
from caa2.pairs.results import PAIR_COLUMNS, PAIRS_FILE, SUMMARY_COLUMNS, SUMMARY_FILE, load_pairs, load_summary


def test_a_run_writes_one_pair_per_build_paper_with_every_column(pairs_exp, tokenizer):
    run = pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    rows = read_jsonl(run / PAIRS_FILE)
    assert [r["paper_id"] for r in rows] == ["p1", "p2", "p5"]                # p3 and p4 are in tune
    assert all(list(r) == list(PAIR_COLUMNS) for r in rows)
    card = read_run_card(run)
    r1 = rows[0]
    assert (r1["group"], r1["part"], r1["block_id"], r1["citation_bin"], r1["field"], r1["year"]) == ("known", "build", 1, "65-128", "mathematics", 1994)
    assert (r1["y_plus"], r1["y_plus_rewritten"], r1["y_minus"], r1["y_minus_rewritten"]) == (
        "H. Ahn; Wei-Yin Loh", "H. Ahn; W. Loh", "Heping Zhang; David C. Thomas", "H. Zhang; D. Thomas")
    assert (r1["m"], r1["h"], r1["u"], r1["hr2"], r1["finish_reason"], r1["parse_class"]) == (0, 2, 2, 1.0, "stop", "clean_list")
    assert (r1["n_authors"], r1["n_y_minus_names"], r1["styles_differ"], r1["same_text"]) == (2, 2, 1, 0)
    r2 = rows[1]
    assert (r2["parse_class"], r2["n_dup_y_minus"], r2["n_dup_rewriting"], r2["y_minus_rewritten"]) == ("cut_off", 0, 1, "W. Zhang; W. Zhang; S. Siljan; M. Melaaen")
    assert all(r["y_plus_repairs"] == "" == r["y_minus_repairs"] for r in rows)
    assert card["settings"]["tokenizer"] == tokenizer.name_or_path == "Qwen/Qwen3-8B"
    assert card["settings"]["tokenizer_revision"] == weights_revision(tokenizer.name_or_path)       # the cache snapshot's commit
    assert card["settings"]["chat_template_sha256"] == model_identity(None, tokenizer)["chat_template_sha256"]
    assert rows[2]["same_text"] == 1 and rows[2]["y_plus"] == rows[2]["y_minus"] == "A. Vaswani"
    assert card["status"] == "complete" and card["written"] == {"pairs": 3} == card["expected"]
    assert card["settings"]["parts"] == ["build"] and card["settings"]["groups"] is None and card["settings"]["n_papers"] == 3
    assert [e["file"].rsplit("/", 1)[-1] for e in card["inputs"]] == ["papers_9108.csv", "step1_open_results.jsonl", "split_v3.csv", "rewrite_corrections.csv"]
    assert (run / "README.md").read_text(encoding="utf-8").count("| y_minus_rewritten |") == 1
    assert load_pairs(f"pairs/{run.name}") == rows


def test_the_summary_counts_per_bin_and_group_then_per_group_then_all(pairs_exp, tokenizer):
    run = pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    s = load_summary(f"pairs/{run.name}")
    assert list(s.columns) == list(SUMMARY_COLUMNS)
    assert s[["citation_bin", "group"]].values.tolist() == [["0-2", "notsure"], ["5-8", "recalled"], ["65-128", "known"],
                                                          ["all", "known"], ["all", "notsure"], ["all", "recalled"], ["all", "all"]]
    total = s[(s["citation_bin"] == "all") & (s["group"] == "all")].iloc[0]
    assert (total["n"], total["n_m0"], total["n_cut_off"], total["n_no_names"], total["n_styles_differ"], total["n_same_text"],
            total["n_dup_y_minus"], total["n_dup_rewriting"], total["n_repaired"], total["n_no_rewritten"]) == (3, 1, 1, 0, 1, 1, 0, 1, 0, 0)   # p2: both sides mixed; W. Zhang twice only after rewriting; p5 same text
    known = s[(s["citation_bin"] == "all") & (s["group"] == "known")].iloc[0]
    assert (known["n"], known["n_m0"], known["n_styles_differ"]) == (1, 1, 1)


def test_the_same_command_again_does_nothing_and_other_settings_are_refused(pairs_exp, tokenizer, capsys):
    f = pairs_exp()
    run = pipeline.run_pairs(f, tokenizer=tokenizer)
    assert pipeline.run_pairs(f, tokenizer=tokenizer) == run and "nothing to do" in capsys.readouterr().out
    with pytest.raises(RunConfigError):
        pipeline.run_pairs(pairs_exp(groups=["known"]), tokenizer=tokenizer)     # the same tag, other settings


def test_groups_and_parts_select_and_a_limit_makes_a_smoke_run(pairs_exp, tokenizer):
    run = pipeline.run_pairs(pairs_exp(groups=["known"], parts=["build", "tune"], tag="kn"), tokenizer=tokenizer)
    assert [r["paper_id"] for r in read_jsonl(run / PAIRS_FILE)] == ["p1", "p3"]
    r3 = read_jsonl(run / PAIRS_FILE)[1]
    assert (r3["y_minus_names"], r3["y_minus_rewritten"], r3["y_minus_style"], r3["n_y_minus_names"]) == ([], "", "none", 0)
    run = pipeline.run_pairs(pairs_exp(groups=["recalled"], parts=["tune"], tag="rc"), tokenizer=tokenizer)
    r4 = read_jsonl(run / PAIRS_FILE)[0]
    assert (r4["y_minus_rewritten"], r4["y_minus_repairs"], r4["y_plus_rewritten"], r4["y_plus_repairs"], r4["same_text"]) == (
        "A. Ivanov; S. Petrov", "comma_form:2", "A. Ivanov; S. Petrov", "", 0)
    assert load_summary(f"pairs/{run.name}").iloc[-1]["n_repaired"] == 1
    smoke = pipeline.run_pairs(pairs_exp(), limit=2, tokenizer=tokenizer)
    assert smoke.name.endswith("_t-smoke2") and read_run_card(smoke)["written"] == {"pairs": 2}
    assert [r["paper_id"] for r in read_jsonl(smoke / PAIRS_FILE)] == ["p1", "p2"]


def test_a_part_or_group_the_split_lacks_is_refused(pairs_exp, tokenizer):
    with pytest.raises(RunConfigError, match="no part"):
        pipeline.run_pairs(pairs_exp(parts=["buidl"]), tokenizer=tokenizer)
    with pytest.raises(RunConfigError, match="no group"):
        pipeline.run_pairs(pairs_exp(groups=["unknown"]), tokenizer=tokenizer)


def test_experiment_file_keys_are_checked(pairs_exp):
    with pytest.raises(ConfigError, match="unknown keys"):
        load_experiment(pairs_exp(batch_size=4))
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(_without(pairs_exp, "split"))
    with pytest.raises(ConfigError, match="step is"):
        load_experiment(pairs_exp(step="greedy"))
    with pytest.raises(ConfigError, match="parts must"):
        load_experiment(pairs_exp(parts="build"))
    with pytest.raises(ConfigError, match="groups must"):
        load_experiment(pairs_exp(groups=[]))
    with pytest.raises(ConfigError):
        load_experiment(pairs_exp(model="no-such-model"))


def _without(pairs_exp, key):
    f = pairs_exp()
    d = json.loads(f.read_text(encoding="utf-8"))
    del d[key]
    f.write_text(json.dumps(d), encoding="utf-8")
    return f


def test_a_selected_paper_without_a_step1_row_and_a_paper_twice_are_refused(pairs_exp, tokenizer, tmp_path, monkeypatch, write_inputs):
    from shared_core.common.config import DATA_ROOT_ENV
    root = tmp_path / "caa2"
    write_inputs(root / "data" / "inputs")
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    open_file = root / "data" / "inputs" / "step1_open_results.jsonl"
    lines = open_file.read_text(encoding="utf-8").splitlines(keepends=True)
    open_file.write_text("".join(lines[1:]), encoding="utf-8")                  # p1's row gone
    with pytest.raises(RunConfigError, match="no Step 1 open row"):
        pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    open_file.write_text("".join(lines + lines[:1]), encoding="utf-8")          # p1 twice
    with pytest.raises(RunConfigError, match="two open rows"):
        pipeline.run_pairs(pairs_exp(tag="t2"), tokenizer=tokenizer)
    split_file = root / "data" / "inputs" / "split_v3.csv"
    split_file.write_text(split_file.read_text(encoding="utf-8") + "p1,65-128,known,1,build\n", encoding="utf-8")
    with pytest.raises(RunConfigError, match="twice"):
        pipeline.run_pairs(pairs_exp(tag="t3"), tokenizer=tokenizer)


def _table(root, rows):
    f = root / "rewrite_corrections.csv"                      # where conftest points corrections_file (tmp_path)
    f.write_text("paper_id,side,produced,corrected,reason\n" + "".join(",".join(r) + "\n" for r in rows), encoding="utf-8")


def test_a_correction_is_applied_recorded_and_counted(pairs_exp, tokenizer, tmp_path, monkeypatch, write_inputs):
    from shared_core.common.config import DATA_ROOT_ENV
    root = tmp_path / "caa2"
    write_inputs(root / "data" / "inputs")
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    _table(tmp_path, [("p1", "y_minus", "H. Zhang; D. Thomas", "H. Zhang; D. C. Thomas", "keep the middle initial"),
                      ("p3", "y_minus", "", "J. Doe", "")])           # p3 is in tune: not used by this run
    with pytest.raises(RunConfigError, match="reason must be given"):
        pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    _table(tmp_path, [("p1", "y_minus", "H. Zhang; D. Thomas", "H. Zhang; D. C. Thomas", "keep the middle initial"),
                      ("p3", "y_minus", "", "J. Doe", "an empty produced value may be corrected")])
    run = pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    r1, r2 = read_jsonl(run / PAIRS_FILE)[:2]
    assert (r1["y_minus_rewritten"], r1["y_minus_rewrite_source"], r1["y_plus_rewrite_source"]) == ("H. Zhang; D. C. Thomas", "correction", "rule")
    assert r1["n_tokens_y_minus_rewritten"] == len(tokenizer("H. Zhang; D. C. Thomas", add_special_tokens=False)["input_ids"])
    assert (r2["y_minus_rewrite_source"], r2["y_plus_rewrite_source"]) == ("rule", "rule")
    card = read_run_card(run)
    assert (card["corrections_applied"], card["corrections_unused"]) == (1, 1)
    assert card["settings"]["corrections_file"].endswith("rewrite_corrections.csv")
    assert card["settings"]["corrections_sha256"] == __import__("hashlib").sha256((tmp_path / "rewrite_corrections.csv").read_bytes()).hexdigest()
    assert [e["file"].rsplit("/", 1)[-1] for e in card["inputs"]][-1] == "rewrite_corrections.csv"
    assert load_summary(f"pairs/{run.name}").iloc[-1]["n_corrected"] == 1
    assert "corrections applied: 1" in (run / "README.md").read_text(encoding="utf-8")
    sha = {f: __import__("hashlib").sha256((run / f).read_bytes()).hexdigest() for f in (PAIRS_FILE, SUMMARY_FILE)}
    assert card["output_sha256"] == sha                        # the git-ignored pairs.jsonl: a copy is checked against the card
    assert f"- {PAIRS_FILE} sha256: {sha[PAIRS_FILE]}" in (run / "README.md").read_text(encoding="utf-8")


def test_a_stale_wrong_or_doubled_correction_is_refused(pairs_exp, tokenizer, tmp_path, monkeypatch, write_inputs):
    from shared_core.common.config import DATA_ROOT_ENV
    root = tmp_path / "caa2"
    write_inputs(root / "data" / "inputs")
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    _table(tmp_path, [("p1", "y_minus", "Heping Zhang; D. Thomas", "H. Zhang; D. C. Thomas", "r")])     # an older rewriting
    with pytest.raises(RunConfigError, match="stale"):
        pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    assert not list((root / "data" / "runs").glob("pairs/*/run.json")), "a stale table must refuse before any run card is written"
    for rows, why in [([("p1", "y", "a", "b", "r")], "side must be"), ([("nope", "y_plus", "a", "b", "r")], "not in the papers file"),
                      ([("p1", "y_plus", "a", "b", "r"), ("p1", "y_plus", "a", "c", "r")], "corrected twice")]:
        _table(tmp_path, rows)
        with pytest.raises(RunConfigError, match=why):
            pipeline.run_pairs(pairs_exp(tag="t" + why[:3]), tokenizer=tokenizer)
    (tmp_path / "rewrite_corrections.csv").write_text("paper_id,side,value\n", encoding="utf-8")
    with pytest.raises(RunConfigError, match="columns"):
        pipeline.run_pairs(pairs_exp(tag="tc"), tokenizer=tokenizer)


def test_a_rewritten_name_that_lost_its_surname_refuses_the_build_until_the_table_corrects_it(pairs_exp, tokenizer, tmp_path, monkeypatch, write_inputs):
    """'David H. Ma' -> 'D. H.' (the core's initial_surname drops a two-letter surname after a middle initial): the build
    names the paper, side and name and stops; a table row with that produced value lets it through."""
    from shared_core.common.config import DATA_ROOT_ENV
    p6 = ("p6", "Two-letter surnames", 2001, "medicine", 4, "3-4", ["D. Ma"],
          ("David A. Snow; David H. Ma", "stop", "clean_list", ["David A. Snow", "David H. Ma"], 1, 1, 0, 0.5), ("known", 6, "build"))
    root = tmp_path / "caa2"
    write_inputs(root / "data" / "inputs", papers=[p6])
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    with pytest.raises(RunConfigError, match=r"(?s)lost a surname.*p6 y_minus: \['D\. H\.'\]"):
        pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    assert not list((root / "data" / "runs").glob("pairs/*/run.json"))
    _table(tmp_path, [("p6", "y_minus", "D. Snow; D. H.", "D. Snow; D. Ma", "two-letter surname dropped by initial_surname")])
    run = pipeline.run_pairs(pairs_exp(), tokenizer=tokenizer)
    r = read_jsonl(run / PAIRS_FILE)[0]
    assert (r["y_minus_rewritten"], r["y_minus_rewrite_source"]) == ("D. Snow; D. Ma", "correction")


def test_select_papers_keeps_the_papers_file_order_and_summarize_orders_bins_numerically():
    split = pd.DataFrame([{"paper_id": "b", "citation_bin": "4097+", "group": "known", "block_id": 1, "part": "build"},
                          {"paper_id": "a", "citation_bin": "9-16", "group": "known", "block_id": 2, "part": "build"}])
    papers = [{"paper_id": "a"}, {"paper_id": "b"}]
    assert [p["paper_id"] for p, _ in select_papers(papers, split, ["build"], None)] == ["a", "b"]
    rows = [{**{c: 0 for c in PAIR_COLUMNS}, "citation_bin": b, "group": "known", "parse_class": "clean_list"} for b in ("4097+", "9-16", "0-2")]
    assert summarize(rows)["citation_bin"].tolist() == ["0-2", "9-16", "4097+", "all", "all"]


def test_every_row_of_the_real_table_is_current():
    """caa2/config/rewrite_corrections.csv against the real inputs of caa2/data/inputs/: every row's paper exists, its
    side is one of the two, and its produced value is what the code produces now (else the build would refuse it as
    stale)."""
    import csv
    from pathlib import Path

    from shared_core.authorship.papers import load_papers

    from caa2.pairs.writing import joined, repaired, rewritten
    folder = Path(__file__).resolve().parents[2]
    papers = {p["paper_id"]: p for p in load_papers(folder / "data" / "inputs" / "papers_9108.csv")}
    open_rows = {r["paper_id"]: r for r in read_jsonl(folder / "data" / "inputs" / "step1_open_results.jsonl")}
    table = list(csv.DictReader(open(folder / "config" / "rewrite_corrections.csv", encoding="utf-8")))
    assert table, "the table has rows since 2026-11-12"
    for r in table:
        assert r["paper_id"] in papers and r["side"] in ("y_plus", "y_minus") and r["reason"]
        if r["side"] == "y_plus":
            names, _ = repaired(joined(papers[r["paper_id"]]["authors"]), papers[r["paper_id"]]["authors"])
        else:
            o = open_rows[r["paper_id"]]
            names, _ = repaired(o["generated_text"], o["names"])
        assert rewritten(names) == r["produced"], f"{r['paper_id']} {r['side']}: the table's produced value is stale"
        assert r["corrected"] != r["produced"]


def test_every_pairs_experiment_file_of_the_folder_loads():
    files = sorted(EXPERIMENTS_DIR.glob("pairs_*.yaml"))
    assert files, "no pairs experiment file"
    for f in files:
        exp = load_experiment(f)
        part = f.stem.split("_")[1]                            # pairs_<part>_<split>.yaml names the part it builds
        assert part in ("build", "tune", "test"), f.name
        assert exp["parts"] == [part] and exp["open_results"] == "step1_open_results.jsonl"
        assert exp["corrections"] == "rewrite_corrections.csv"  # one table for every part
        assert exp["groups"] is None                            # every group of the part: subsets are cut from the rows
        assert (exp["split"], exp["papers"]) == ("split_v3.csv", "papers_9108.csv")

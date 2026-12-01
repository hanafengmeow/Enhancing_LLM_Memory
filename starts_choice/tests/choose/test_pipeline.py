"""The choose step end to end on the tiny random model: one question a paper over all its options, in the orders of
the experiment file; the rows, the run card, the shards, and what is refused."""

import json
from pathlib import Path

import pytest

from shared_core.authorship.questions.numbered import shifts
from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.choose.pipeline import load_experiment, run_choose
from starts_choice.choose.results import QUESTION_COLUMNS, load_shards
from starts_choice.lists.results import load_options

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def read(run, name="questions"):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))


def test_the_run_end_to_end(listed, choose_exp, tokenizer, tiny_model):
    """Every option of a paper is shown in its one question: p1 has 3 options (2 orders), p2 has 2 (2 orders). The
    numbers of a question are the paper's option numbers in a seeded order; nothing is parsed or picked, and no true
    author reaches the rows."""
    lists_run = listed()
    options = load_options(lists_run)["options"]
    run = run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer)
    assert is_finished(run) and run.name.endswith("_qwen3-32b_c")
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "questions.jsonl.gz", "run.json"]
    rows = read(run)
    assert all(list(r) == list(QUESTION_COLUMNS) for r in rows)
    by_paper = {}
    for r in rows:
        by_paper.setdefault(r["paper_id"], []).append(r)
    assert list(by_paper) == ["p1", "p2", "p3", "p4", "p5", "p6"]
    for pid, asked in by_paper.items():
        n = len(options[pid])
        assert [r["order"] for r in asked] == list(range(len(shifts(n, 2)))) and [r["shift"] for r in asked] == shifts(n, 2)
        assert all(r["n_options"] == n and sorted(r["shown"]) == list(range(1, n + 1)) for r in asked)      # every option, once
        assert all(r["n_tokens"] == len(r["token_ids"]) <= 3 and len(r["first"]["digits"]) == 10 and r["second"] == {} for r in asked)
    assert len(by_paper["p1"]) == 2 and by_paper["p1"][0]["n_options"] == 3
    assert not {"chosen", "number", "picked", "gold"} & set(rows[0]) and "Cy Diaz" not in json.dumps(rows)   # a true author of p1 never written
    card = read_run_card(run)
    s, w = card["settings"], card["written"]
    assert s["lists_run"] == f"lists/{lists_run.name}" == card["upstream_runs"][0] and s["n_orders"] == 2 and s["seed"] == 11
    assert (s["shard"], s["limit"], s["n_papers"]) == (None, None, 6) and len(s["prompt_sha256"]) == 64
    assert w["papers"] == 6 and w["papers_not_asked"] == 0 and w["questions"] == len(rows) and w["second_position_passes"] == 0
    assert [e["file"].rsplit("/", 1)[-1] for e in card["inputs"]] == ["papers_tune.jsonl", "mc_choose_lists_v2.txt"]
    assert run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer) == run          # complete: nothing to do
    with pytest.raises(RunConfigError, match="different settings|other settings"):
        run_choose(choose_exp("choose_other.yaml", seed=12), model=tiny_model, tokenizer=tokenizer)


def test_the_experiment_file_says_after_which_digits_the_second_position_is_read(listed, choose_exp, tokenizer, tiny_model):
    listed()
    run = run_choose(choose_exp(second_digits="all"), model=tiny_model, tokenizer=tokenizer)
    rows = read(run)
    assert all(list(r["second"]) == [str(d) for d in range(1, 10)] for r in rows)
    assert read_run_card(run)["settings"]["second_digits"] == "all" and read_run_card(run)["written"]["second_position_passes"] == 9 * len(rows)


def test_a_paper_with_one_option_is_not_asked(listed, choose_exp, tokenizer, tiny_model):
    """p2's candidates "Max Other", "Eve Stone" x3: with the last three judged no names it has one option, nothing to
    choose, no row; the run card counts it."""
    listed(labels_of={"Max Other": ["names", "no_names", "no_names", "no_names"]})
    run = run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer)
    assert "p2" not in {r["paper_id"] for r in read(run)}
    assert (read_run_card(run)["written"]["papers"], read_run_card(run)["written"]["papers_not_asked"]) == (5, 1)


def test_shards_split_the_papers_and_are_read_as_one(listed, choose_exp, tokenizer, tiny_model):
    listed()
    runs = [run_choose(choose_exp(), shard=(i, 2), model=tiny_model, tokenizer=tokenizer) for i in (1, 2)]
    assert [r.name.split("_", 2)[2] for r in runs] == ["c-s1of2", "c-s2of2"]
    assert [sorted({q["paper_id"] for q in read(r)}) for r in runs] == [["p1", "p3", "p5"], ["p2", "p4", "p6"]]
    whole = run_choose(choose_exp("choose_w.yaml", tag="w"), model=tiny_model, tokenizer=tokenizer)
    got = load_shards("c", 2, "qwen3-32b", ["p1", "p2", "p3", "p4", "p5", "p6"])
    assert len(got["runs"]) == 2 and sorted(got["questions"]) == ["p1", "p2", "p3", "p4", "p5", "p6"]
    key = lambda r: (r["paper_id"], r["order"], r["shown"], r["generated_text"], r["token_ids"])         # noqa: E731
    assert sorted(key(q) for rows in got["questions"].values() for q in rows) == sorted(key(q) for q in read(whole))
    with pytest.raises(UpstreamError, match="not exactly the 3 of shard 1 of 2"):
        load_shards("c", 2, "qwen3-32b", ["p2", "p1", "p3", "p4", "p5", "p6"])            # a paper of another shard
    with pytest.raises(UpstreamError, match="holds 3 asked papers and 0 not asked, not exactly the 4 of shard 1 of 2"):
        load_shards("c", 2, "qwen3-32b", ["p1", "p2", "p3", "p4", "p5", "p6", "p7"])      # its share has a paper it neither asked nor counted
    card = json.loads((runs[1] / "run.json").read_text())
    (runs[1] / "run.json").write_text(json.dumps({**card, "written": {**card["written"], "papers_not_asked": 1}}))
    with pytest.raises(UpstreamError, match="holds 3 asked papers and 1 not asked, not exactly the 3 of shard 2 of 2"):
        load_shards("c", 2, "qwen3-32b", ["p1", "p2", "p3", "p4", "p5", "p6"])            # counts that do not add up to its share


def test_limit_takes_the_first_papers_into_a_smoke_run(listed, choose_exp, tokenizer, tiny_model):
    listed()
    run = run_choose(choose_exp(), limit=2, model=tiny_model, tokenizer=tokenizer)
    assert run.name.endswith("_c-smoke2") and {r["paper_id"] for r in read(run)} == {"p1", "p2"}
    assert read_run_card(run)["settings"]["limit"] == 2


def test_a_lists_run_that_does_not_fit_is_refused(listed, choose_exp, copy_root, tokenizer, tiny_model):
    with pytest.raises(UpstreamError, match="0 complete runs tagged l under lists/"):
        run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer)
    run = listed()
    card = json.loads((run / "run.json").read_text())
    changed = json.loads(json.dumps(card))
    changed["settings"]["n_papers"] = 5
    (run / "run.json").write_text(json.dumps(changed))
    with pytest.raises(UpstreamError, match="a run of 5 papers .* the input files hold 6"):
        run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer)
    changed = json.loads(json.dumps(card))
    changed["inputs"][0]["sha256"] = "0" * 64
    (run / "run.json").write_text(json.dumps(changed))
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\['00000000'\\], the input files read here"):
        run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer)
    (run / "run.json").write_text(json.dumps(card))
    assert not list((copy_root / "data" / "runs").glob("choose/*"))                       # nothing was started


@pytest.mark.parametrize("change, message", [
    ({"menus": [8]}, "unknown keys"), ({"step": "lists"}, "step"), ({"n_orders": 0}, "n_orders"), ({"batch_size": True}, "batch_size"),
    ({"answer_max_new_tokens": 0}, "answer_max_new_tokens"), ({"seed": "x"}, "seed"), ({"papers": []}, "papers"),
    ({"second_digits": "every"}, "second_digits is one of"),
    ({"lists_tag": ""}, "lists_tag"), ({"prompt": "nothing.txt"}, "no prompt file"), ({"model": "gpt"}, "unknown model")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(choose_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(choose_exp(**change))


def test_a_missing_key_is_refused_and_the_design_s_file_loads(choose_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(choose_exp(drop=("seed",)))
    exp = load_experiment("choose_starts_all_v3.yaml")
    assert (exp["lists_tag"], exp["prompt"], exp["n_orders"], exp["answer_max_new_tokens"], exp["seed"], exp["tag"]) == \
        ("starts-all-v3", "mc_choose_lists_v2.txt", 4, 16, 42, "starts-all-v3")
    assert exp["second_digits"] == "leading"                             # the user, 2026-12-01, after the smoke test read all
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]

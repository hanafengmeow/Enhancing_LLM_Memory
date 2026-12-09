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
        assert all(len(r["token_logps"]) == r["n_tokens"] and (r["end_logp"] is None) == (r["finish_reason"] == "length") for r in asked)
        assert all(list(r["first"]) == ["digits", "end", "top"] for r in asked)          # first_words []: no word is read
    assert len(by_paper["p1"]) == 2 and by_paper["p1"][0]["n_options"] == 3
    assert not {"chosen", "number", "picked", "gold"} & set(rows[0]) and "Cy Diaz" not in json.dumps(rows)   # a true author of p1 never written
    card = read_run_card(run)
    s, w = card["settings"], card["written"]
    assert s["options_run"] == f"lists/{lists_run.name}" == card["upstream_runs"][0] and s["n_orders"] == 2 and s["seed"] == 11
    assert (s["options_step"], s["options_tag"], s["first_words"]) == ("lists", "l", []) and "lists_run" not in s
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
    ({"options_tag": ""}, "options_tag"), ({"prompt": "nothing.txt"}, "no prompt file"), ({"model": "gpt"}, "unknown model"),
    ({"options_step": "answers"}, "options_step is one of"), ({"lists_tag": "l"}, "unknown keys"),
    ({"first_words": "none"}, "first_words must be a list"), ({"first_words": ["none", "none"]}, "first_words must be a list"),
    ({"first_words": [" none"]}, "first_words must be a list"), ({"first_words": [""]}, "first_words must be a list")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(choose_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(choose_exp(**change))


def test_a_missing_key_is_refused_and_the_design_s_file_loads(choose_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(choose_exp(drop=("seed",)))
    exp = load_experiment("choose_starts_all_v3.yaml")
    assert (exp["options_tag"], exp["prompt"], exp["n_orders"], exp["answer_max_new_tokens"], exp["seed"], exp["tag"]) == \
        ("starts-all-v3", "mc_choose_lists_v2.txt", 4, 16, 42, "starts-all-v3")
    assert (exp["options_step"], exp["first_words"]) == ("lists", [])
    assert exp["second_digits"] == "leading"                             # the user, 2026-12-01, after the smoke test read all
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]


def test_a_complete_run_recorded_with_the_old_names_is_still_the_same_run(listed, choose_exp, tokenizer, tiny_model):
    """The runs of 2026-12-01 recorded lists_tag and lists_run, and no first_words. The same command finds such a run
    complete with the same settings (nothing to do), and other settings are still refused."""
    listed()
    run = run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer)
    card = json.loads((run / "run.json").read_text())
    s = dict(card["settings"])
    old = {k: v for k, v in s.items() if k not in ("options_step", "options_tag", "options_run", "first_words")}
    old.update(lists_tag=s["options_tag"], lists_run=s["options_run"])
    (run / "run.json").write_text(json.dumps({**card, "settings": old}))
    before = (run / "questions.jsonl.gz").read_bytes()
    assert run_choose(choose_exp(), model=tiny_model, tokenizer=tokenizer) == run and (run / "questions.jsonl.gz").read_bytes() == before
    assert json.loads((run / "run.json").read_text())["settings"] == old       # the finished run's card is not rewritten
    with pytest.raises(RunConfigError, match="other settings \\(seed\\)"):
        run_choose(choose_exp("choose_other.yaml", seed=12), model=tiny_model, tokenizer=tokenizer)
    with pytest.raises(RunConfigError, match="other settings"):
        run_choose(choose_exp("choose_words.yaml", first_words=["none"]), model=tiny_model, tokenizer=tokenizer)


NAMES = dict(options_step="people", options_tag="pp", prompt="mc_write_names.txt", tag="n", answer_max_new_tokens=4)
NOT_READ = ("second_digits", "first_words")                  # the keys only the numbered question reads


def _people_run(tmp_path, show="all", rank_by=None):
    """A people run (tag pp) over the lists run tagged l: every spelling shown (the user, 2026-12-09); its folder."""
    from starts_choice.people.pipeline import run_people
    exp = tmp_path / "exp" / "people_pp.yaml"
    exp.parent.mkdir(parents=True, exist_ok=True)
    exp.write_text(json.dumps(dict(description="test", step="people", tag="pp", model="qwen3-32b", papers=["papers_tune.jsonl"],
                                   lists_tag="l", show=show, rank_by=rank_by)), encoding="utf-8")
    return run_people(exp)


def test_the_names_question_asks_about_every_spelling_of_a_people_run(listed, choose_exp, tmp_path, tokenizer, tiny_model):
    """The user, 2026-12-09: the options are the spellings of the people run the experiment file names, every one of
    them shown on one line, separated by "; ", in a seeded order and its rotations; a paper with one spelling or more
    is asked; the answer is stored raw (no read-out, nothing parsed)."""
    from starts_choice.choose.names import names_prompt
    from starts_choice.choose.questions import prompt_file
    from starts_choice.choose.results import NAMES_QUESTION_COLUMNS
    from starts_choice.people.results import load_options as load_people
    listed()
    people_run = _people_run(tmp_path)
    people = load_people(people_run)["options"]
    run = run_choose(choose_exp("choose_n.yaml", drop=NOT_READ, **NAMES), model=tiny_model, tokenizer=tokenizer)
    rows = read(run)
    assert rows and {r["paper_id"] for r in rows} == {pid for pid, opts in people.items() if opts}
    papers = {p["paper_id"]: p for p in map(json.loads, (copy_root_of(run) / "data" / "inputs" / "papers_tune.jsonl").read_text().splitlines())}
    for r in rows:
        opts = people[r["paper_id"]]
        n = len(opts)
        assert list(r) == list(NAMES_QUESTION_COLUMNS) and r["n_options"] == n and sorted(r["shown"]) == list(range(1, n + 1))
        assert len(r["token_logps"]) == r["n_tokens"] <= 4 and (r["end_logp"] is None) == (r["finish_reason"] == "length")
        p = papers[r["paper_id"]]
        line = [opts[x - 1]["text"] for x in r["shown"]]                  # the names in the order this question showed them
        prompt = names_prompt(tokenizer, prompt_file("mc_write_names.txt"), p["title"], p["year"], line)
        assert r["prompt_tokens"] == len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    p1 = [r for r in rows if r["paper_id"] == "p1"]
    assert [r["shift"] for r in p1] == shifts(len(people["p1"]), 2) and p1[0]["shown"] != p1[1]["shown"]
    card = read_run_card(run)
    s, w = card["settings"], card["written"]
    assert (s["options_step"], s["options_tag"], s["options_run"]) == ("people", "pp", f"people/{people_run.name}")
    assert not set(NOT_READ) & set(s) and card["upstream_runs"] == [f"people/{people_run.name}"]
    assert [e["file"].rsplit("/", 1)[-1] for e in card["inputs"]] == ["papers_tune.jsonl", "mc_write_names.txt"]
    assert w["papers"] + w["papers_not_asked"] == 6 and "second_position_passes" not in w
    assert w["answers_cut"] == sum(r["finish_reason"] == "length" for r in rows)
    assert "a paper with fewer than 1 options has no question" in card["not_asked"]
    text = (run / "README.md").read_text()
    assert "names question" in text and "| `first` |" not in text and all(f"| `{c}` |" in text for c in NAMES_QUESTION_COLUMNS)
    assert "Cy Diaz" not in json.dumps(rows)                                       # a true author of p1 never written
    assert run_choose(choose_exp("choose_n.yaml", drop=NOT_READ, **NAMES), model=tiny_model, tokenizer=tokenizer) == run
    with pytest.raises(UpstreamError, match="0 complete runs tagged l under people/"):       # a lists tag is no people run
        run_choose(choose_exp("choose_wrong.yaml", drop=NOT_READ, **{**NAMES, "options_tag": "l", "tag": "w"}),
                   model=tiny_model, tokenizer=tokenizer)


def copy_root_of(run):
    """The data root a run folder lies in (<root>/data/runs/choose/<run>)."""
    return run.parents[3]


def test_a_people_run_that_does_not_fit_is_refused(listed, choose_exp, tmp_path, tokenizer, tiny_model):
    """A people run of other input files (sha256) or another number of papers is refused before anything is asked."""
    listed()
    people_run = _people_run(tmp_path)
    card = json.loads((people_run / "run.json").read_text())
    changed = json.loads(json.dumps(card))
    changed["inputs"][0]["sha256"] = "0" * 64
    (people_run / "run.json").write_text(json.dumps(changed))
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\['00000000'\\]"):
        run_choose(choose_exp("choose_n.yaml", drop=NOT_READ, **NAMES), model=tiny_model, tokenizer=tokenizer)
    changed = json.loads(json.dumps(card))
    changed["settings"]["n_papers"] = 5
    (people_run / "run.json").write_text(json.dumps(changed))
    with pytest.raises(UpstreamError, match="a run of 5 papers"):
        run_choose(choose_exp("choose_n.yaml", drop=NOT_READ, **NAMES), model=tiny_model, tokenizer=tokenizer)
    assert not list(copy_root_of(people_run).glob("data/runs/choose/*"))


@pytest.mark.parametrize("change, drop, message", [
    ({**NAMES, "first_words": ["none"]}, ("second_digits",), "\\['first_words'\\] are not read by the question over a people run"),
    ({**NAMES, "second_digits": "leading"}, ("first_words",), "\\['second_digits'\\] are not read"),
    (NAMES, (), "\\['second_digits', 'first_words'\\] are not read"),
    ({}, ("second_digits",), "missing keys \\['second_digits'\\]"),
    ({**NAMES, "prompt": "mc_choose_lists_v2.txt"}, NOT_READ, "the question over a people run puts its options at \\{names\\}"),
    ({"prompt": "mc_write_names.txt"}, (), "the question over a lists run puts its options at \\{options\\}"),
    ({**NAMES, "answer_max_new_tokens": 0}, NOT_READ, "answer_max_new_tokens"),
    ({}, ("options_step",), "options_step is one of")])
def test_the_keys_of_each_question_are_required_and_no_other(choose_exp, change, drop, message):
    """The numbered question (a lists run) reads second_digits and first_words; the names question (a people run)
    reads neither, so a file that sets them is refused (a setting nothing reads would look as if it mattered)."""
    with pytest.raises(ConfigError, match=message):
        load_experiment(choose_exp(drop=drop, **change))


GROUPS = ("first8", "first16", "all")
MODELS = {"": ("qwen3-32b", 16), "_72b": ("qwen2.5-72b", 8)}


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("suffix", MODELS)
def test_the_names_experiment_files_load_and_name_their_people_runs(group, suffix):
    """Six files, one per model and group (the user, 2026-12-09): the names question over the people run of the group,
    4 rotations, seed 42, the user's prompt; only the model, the group and the batch size differ."""
    exp = load_experiment(f"choose_names_{group}_v3{suffix}.yaml")
    model, batch = MODELS[suffix]
    tag = f"starts-{group}-v3c" if suffix == "" else f"starts-{group}-v3"   # Qwen3-32B's v3 and v3b people runs of 2026-12-09: rules before
    assert (exp["options_step"], exp["options_tag"], exp["prompt"]) == ("people", tag, "mc_write_names_v2.txt")
    assert (exp["n_orders"], exp["seed"], exp["batch_size"], exp["model"]) == (4, 42, batch, model)
    assert exp["answer_max_new_tokens"] == 512           # the user, 2026-12-09, after the smoke tests cut 18-33 of 80 answers
    assert exp["tag"] == f"names-{group}-v3" and not set(NOT_READ) & set(exp)
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]
    from starts_choice.people.pipeline import load_experiment as people_experiment
    people = people_experiment(f"people_starts_{group}_v3{suffix}.yaml")       # the people run it reads
    assert (people["tag"], people["model"], people["papers"]) == (exp["options_tag"], model, exp["papers"])


@pytest.mark.parametrize("name, model, tag, batch", [("choose_starts_first16_v3.yaml", "qwen3-32b", "starts-first16-v3", 16),
                                                     ("choose_starts_first8_v3_72b.yaml", "qwen2.5-72b", "starts-first8-v3", 8),
                                                     ("choose_starts_first16_v3_72b.yaml", "qwen2.5-72b", "starts-first16-v3", 8)])
def test_the_list_question_files_of_the_new_groups_change_only_the_model_menu_and_batch(name, model, tag, batch):
    """The list question over the lists of the first 16 starts (Qwen3-32B) and of the first 8 and 16 (Qwen2.5-72B): as
    the list question's existing files, with only the model, the lists run's tag, the run's tag and the batch size."""
    exp = load_experiment(name)
    base = load_experiment("choose_starts_first8_v3.yaml")
    assert (exp["model"], exp["options_tag"], exp["tag"], exp["batch_size"]) == (model, tag, tag, batch)
    same = [k for k in base if k not in ("description", "model", "options_tag", "tag", "batch_size", "file")]
    assert {k: exp[k] for k in same} == {k: base[k] for k in same}
    from starts_choice.lists.pipeline import load_experiment as lists_experiment
    lists = lists_experiment(f"lists_{name.removeprefix('choose_')}")
    assert (lists["tag"], lists["model"]) == (exp["options_tag"], model)

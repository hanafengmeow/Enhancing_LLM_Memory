"""pipeline.py, end to end on a tiny Step 2 run (paper 0: no list, no person; paper 1: one list of two people; paper 2:
three lists of four people): the rows expected computed from the plan (lists 3, names 2 + 3; papers with too few
options get no row), each row's ``shown`` the seeded base order rotated, every number of an answer mapped back to the
option the prompt showed there, the raw answer recorded as written (no parse), a person written in two spellings shown
once, the batches cut after sorting by prompt length, a resume after a stopped batch, and the refusals: a misspelt key,
a bad seed, an options setting the question does not take, a Step 2 run that is incomplete or does not fit, a plan
with no question, a row that is not the step's columns. The tiny random Qwen3 model is passed everywhere, never the
real one."""

import json
import re

import pytest

pytest.importorskip("torch")

from gen_select.choose import pipeline  # noqa: E402
from gen_select.choose.numbered import numbered_options, rotated, shifts, shuffled  # noqa: E402
from gen_select.choose.questions import QUESTIONS  # noqa: E402
from gen_select.choose.results import CHOICE_COLUMNS, iter_choices  # noqa: E402
from gen_select.common.rows import RowSchemaError  # noqa: E402
from gen_select.group.results import iter_groups  # noqa: E402
from shared_core.common.config import ConfigError, runs_dir  # noqa: E402
from shared_core.common.files import sha256_file  # noqa: E402
from shared_core.common.runs import RunConfigError, UpstreamError, read_run_card, resolve_run  # noqa: E402
from shared_core.llm.batching import token_ids  # noqa: E402
from shared_core.llm.generation import Generated  # noqa: E402

ANSWERS = [["I do not know."] * 3, ["A. One; B. Two"] * 3, ["A. One", "C. Three", "D. Four; E. Five"]]


def _exp(tmp_path, group_run, question="lists", **change):
    f = tmp_path / f"choose_{question}.yaml"
    f.write_text(json.dumps({"description": "d", "step": "choose", "model": "qwen3-32b", "tag": f"ch-{question}",
                             "group_run": group_run, "question": question, "options": "all", "rule": None,
                             "papers": "papers_9108.csv", "paper_fraction": None, "seed": 42, "n_orders": 3,
                             "batch_order": "length", "batch_size": 2,
                             "max_new_tokens": 4, **change}), encoding="utf-8")
    return f


def _asked(prompt):
    """The numbered lines of the question asked (after the prompt's examples): {number: text}."""
    asked = prompt.rsplit("Now, answer the following question:", 1)[1]
    return {int(n): t for n, t in re.findall(r"^(\d+): (.*)$", asked, re.M)}


def _expected_rows(group_run, question, n_orders=3):
    """The rows a run must write, computed from the Step 2 run alone: per paper with enough options, its distinct
    shifts."""
    q = QUESTIONS[question]
    sizes = [len(q.options_of(g, "all", None)) for g in iter_groups(group_run)]
    return sum(len(shifts(n, n_orders)) for n in sizes if n >= q.MIN_ASKED)


def test_lists_rows_hold_the_seeded_order_rotated_and_the_raw_answer(tmp_path, make_group_run, tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-e2e", ANSWERS)
    run = pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-e2e"), model=tiny_model, tokenizer=tokenizer)
    rows = list(iter_choices(f"choose/{run.name}"))
    card = read_run_card(run)
    assert card["written"] == card["expected"] == {"choose": _expected_rows(group_run, "lists")} == {"choose": 3}
    assert {r["paper_id"] for r in rows} == {ids[2]}                   # paper 0 (no list) and 1 (one list): no row
    base = [o["id"] for o in shuffled([{"id": i} for i in range(3)], 42, ids[2])]
    assert sorted((r["order"], r["shift"], tuple(r["shown"])) for r in rows) == \
        [(k, k, tuple(rotated(base, k))) for k in range(3)]
    for r in rows:                                                     # recorded as written, nothing read from it
        assert set(r) == set(CHOICE_COLUMNS) and r["n_options"] == 3 and isinstance(r["generated_text"], str)
        assert r["finish_reason"] in ("stop", "length") and 0 <= r["n_tokens"] <= 4
    assert card["settings"]["prompt_sha256"] == sha256_file(QUESTIONS["lists"].PROMPT_FILE)
    assert (card["settings"]["seed"], card["settings"]["n_papers"], card["settings"]["n_papers_asked"]) == (42, 3, 1)
    assert sorted(f.name for f in run.iterdir() if "jsonl" in f.name) == ["choices.jsonl.gz"]


def test_every_number_maps_back_through_shown_to_the_option_the_prompt_showed(tmp_path, make_group_run, monkeypatch,
                                                                              tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-map", ANSWERS)
    text_of = {p["person"]: p["name"] for g in iter_groups(group_run) for p in g["people"] if g["paper_id"] == ids[2]}

    def answer_every_number(model, tok, prompts, max_new_tokens=None, batch_size=8):
        return [Generated(", ".join(str(n) for n in _asked(p)), [7, 8], "stop", 0) for p in prompts]

    seen = []
    real = pipeline.answered_rows
    monkeypatch.setattr(pipeline, "generate_batch", answer_every_number)
    monkeypatch.setattr(pipeline, "answered_rows", lambda m, t, mx, b, batch: seen.extend(batch) or real(m, t, mx, b, batch))
    run = pipeline.run_choose(_exp(tmp_path, group_run, "names", tag="ch-map", max_new_tokens=16), model=tiny_model,
                              tokenizer=tokenizer)
    prompts = {(pid, k): prompt for pid, k, _, _, prompt in seen}
    for r in iter_choices(f"choose/{run.name}"):
        lines = _asked(prompts[(r["paper_id"], r["order"])])
        assert r["generated_text"] == ", ".join(str(n) for n in range(1, r["n_options"] + 1))   # raw, unparsed
        assert r["n_tokens"] == 2
        if r["paper_id"] == ids[2]:
            assert all(lines[x] == text_of[r["shown"][x - 1]] for x in lines)                 # number x -> shown[x-1]
        assert sorted(lines) == list(range(1, r["n_options"] + 1)) == list(lines)       # numbered 1..n in order
        assert numbered_options([lines[x] for x in lines]) + "\nAnswer:" in prompts[(r["paper_id"], r["order"])]


def test_a_person_written_in_two_spellings_is_shown_once_by_the_first(tmp_path, make_group_run, monkeypatch,
                                                                     tiny_model, tokenizer):
    answers = [["I do not know."] * 3, ["Alexander Teplov; B. Two", "A. Teplov; B. Two", "A. Teplov"]]
    group_run, ids = make_group_run("ch-spell", answers)
    people = next(g["people"] for g in iter_groups(group_run) if g["paper_id"] == ids[1])
    assert [p["name"] for p in people] == ["Alexander Teplov", "B. Two"]                  # Step 2 made them one person
    seen = []
    monkeypatch.setattr(pipeline, "generate_batch",
                        lambda m, t, prompts, **k: seen.extend(prompts) or [Generated("none", [], "stop", 0)] * len(prompts))
    run = pipeline.run_choose(_exp(tmp_path, group_run, "names", tag="ch-spell"), model=tiny_model, tokenizer=tokenizer)
    assert len(seen) == read_run_card(run)["expected"]["choose"] == 2
    for p in seen:
        assert sorted(_asked(p).values()) == ["Alexander Teplov", "B. Two"]                 # never "A. Teplov"


def test_batches_are_cut_after_sorting_by_prompt_length_longest_first(tmp_path, make_group_run, monkeypatch,
                                                                      tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-sort", ANSWERS)
    calls = []
    monkeypatch.setattr(pipeline, "generate_batch",
                        lambda m, t, prompts, **k: calls.append(list(prompts)) or [Generated("1", [], "stop", 0)] * len(prompts))
    run = pipeline.run_choose(_exp(tmp_path, group_run, "names", tag="ch-sort", batch_size=2), model=tiny_model,
                              tokenizer=tokenizer)
    lengths = [len(token_ids(tokenizer, p)) for batch in calls for p in batch]
    assert [len(b) for b in calls] == [2, 2, 1] and lengths == sorted(lengths, reverse=True)
    rows = list(iter_choices(f"choose/{run.name}"))
    assert [r["batch_index"] for r in rows] == [0, 0, 1, 1, 2]
    assert [r["paper_id"] for r in rows[:3]] == [ids[2]] * 3            # 4 names make longer prompts than 2
    assert [r["paper_id"] for r in rows[3:]] == [ids[1]] * 2


def test_a_run_stopped_after_one_batch_resumes_and_answers_every_order_once(tmp_path, make_group_run, monkeypatch,
                                                                            tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-resume", ANSWERS)
    real, calls = pipeline.generate_batch, []

    def stop_at_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "generate_batch", stop_at_the_second_batch)
    exp = _exp(tmp_path, group_run, "names", tag="ch-resume", batch_size=1)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_choose(exp, model=tiny_model, tokenizer=tokenizer)
    run = next(runs_dir("choose").glob("*_ch-resume"))
    first = (run / "choices.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(first) == 1                                              # batch 0 only
    monkeypatch.setattr(pipeline, "generate_batch", real)
    pipeline.run_choose(exp, model=tiny_model, tokenizer=tokenizer)
    rows = list(iter_choices(f"choose/{run.name}"))
    assert json.loads(first[0]) == rows[0]                              # batch 0 kept, not asked again
    assert [r["batch_index"] for r in rows] == list(range(5))
    assert sorted((r["paper_id"], r["order"]) for r in rows) == sorted([(ids[1], k) for k in range(2)] +
                                                                       [(ids[2], k) for k in range(3)])
    assert read_run_card(run)["written"] == {"choose": _expected_rows(group_run, "names")}


@pytest.mark.parametrize("change", [{"n_order": 3}, {"seeds": 42}, {"seed": -1}, {"seed": "42"}, {"seed": True},
                                    {"options": 4}, {"rule": "count_then_names"}, {"question": "people"},
                                    {"n_orders": 0}, {"paper_fraction": 0}, {"paper_fraction": -0.1},
                                    {"paper_fraction": 1.5}, {"paper_fraction": True}, {"paper_fraction": "0.05"},
                                    {"batch_order": "random"}, {"batch_order": None}])
def test_a_misspelt_key_or_a_setting_the_question_does_not_take_is_refused(tmp_path, change, tiny_model, tokenizer):
    exp = json.loads(_exp(tmp_path, "group/x", "names").read_text(encoding="utf-8"))
    for missing, spelt in (("n_orders", "n_order"), ("seed", "seeds")):
        if spelt in change:
            exp.pop(missing)
    exp.update(change, tag="ch-refused")
    f = tmp_path / "choose_bad.yaml"
    f.write_text(json.dumps(exp), encoding="utf-8")
    with pytest.raises(ConfigError):
        pipeline.run_choose(f, model=tiny_model, tokenizer=tokenizer)
    assert not list(runs_dir("choose").glob("*_ch-refused"))


@pytest.mark.parametrize("case", ["model", "papers", "incomplete", "rule"])
def test_a_step2_run_that_does_not_fit_is_refused_before_a_folder_is_made(tmp_path, make_group_run, case, tiny_model,
                                                                          tokenizer):
    group_run, _ = make_group_run(f"ch-bad-{case}", ANSWERS, model="qwen3-8b" if case == "model" else "qwen3-32b",
                                  papers_sha256="0" * 64 if case == "papers" else None)
    if case == "incomplete":
        card = resolve_run(group_run) / "run.json"
        card.write_text(json.dumps({**json.loads(card.read_text(encoding="utf-8")), "status": "started"}),
                        encoding="utf-8")
    change = {"options": 2, "rule": "name_frequency"} if case == "rule" else {}     # the run ranked count_then_names only
    with pytest.raises(UpstreamError):
        pipeline.run_choose(_exp(tmp_path, group_run, tag=f"ch-bad-{case}", **change), model=tiny_model,
                            tokenizer=tokenizer)
    assert not list(runs_dir("choose").glob(f"*_ch-bad-{case}"))


def test_a_plan_with_no_question_is_refused(tmp_path, make_group_run, tiny_model, tokenizer):
    group_run, _ = make_group_run("ch-noq", ANSWERS[:2])                    # no paper has 2 lists
    with pytest.raises(RunConfigError):
        pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-noq"), model=tiny_model, tokenizer=tokenizer)
    assert not list(runs_dir("choose").glob("*_ch-noq"))


def test_a_row_that_is_not_the_steps_columns_is_never_written(tmp_path, make_group_run, monkeypatch, tiny_model,
                                                             tokenizer):
    group_run, _ = make_group_run("ch-schema", ANSWERS)
    real = pipeline.answered_rows
    monkeypatch.setattr(pipeline, "answered_rows", lambda *a: [{**r, "extra": 1} for r in real(*a)])
    with pytest.raises(RowSchemaError):
        pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-schema"), model=tiny_model, tokenizer=tokenizer)
    run = next(runs_dir("choose").glob("*_ch-schema"))
    assert not (run / "choices.jsonl").exists() or not (run / "choices.jsonl").read_text(encoding="utf-8")


def _bins(sizes):
    return [{"paper_id": f"{b}-{i}", "citation_bin": b} for b, n in sizes.items() for i in range(n)]


def test_bin_share_takes_the_same_share_of_every_bin_rounded_half_up_and_seeded():
    papers = _bins({"0-2": 800, "2049-4096": 326, "4097+": 122, "small": 10})
    keep = pipeline.bin_share(papers, 0.05, 42)
    per_bin = {b: sum(pid.startswith(b + "-") for pid in keep) for b in ("0-2", "2049-4096", "4097+", "small")}
    assert per_bin == {"0-2": 40, "2049-4096": 16, "4097+": 6, "small": 1}      # 0.5 of the 10 rounds up to 1
    assert pipeline.bin_share(list(reversed(papers)), 0.05, 42) == keep        # the input order does not matter
    assert pipeline.bin_share(papers, 0.05, 7) != keep                          # the seed does
    assert pipeline.bin_share(papers, 1, 42) == {p["paper_id"] for p in papers}


def test_bin_share_refuses_a_bin_left_with_no_paper():
    with pytest.raises(ConfigError, match="bin small"):
        pipeline.bin_share(_bins({"big": 800, "small": 10}), 0.04, 42)


def test_paper_fraction_asks_only_the_papers_of_bin_share(tmp_path, make_group_run, monkeypatch, tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-frac", [ANSWERS[2], ANSWERS[2], ANSWERS[2]])
    picked = {}

    def share(papers, fraction, seed):
        picked["args"] = (fraction, seed)
        return {ids[1]}
    monkeypatch.setattr(pipeline, "bin_share", share)
    run = pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-frac", paper_fraction=0.05), model=tiny_model,
                              tokenizer=tokenizer)
    rows = list(iter_choices(f"choose/{run.name}"))
    s = read_run_card(run)["settings"]
    assert picked["args"] == (0.05, 42) and {r["paper_id"] for r in rows} == {ids[1]} and len(rows) == 3
    assert (s["paper_fraction"], s["n_papers"], s["n_papers_asked"]) == (0.05, 1, 1)


def test_by_bins_takes_one_paper_of_every_bin_per_turn_with_all_its_orders():
    papers = {"a": {"citation_bin": "x"}, "b": {"citation_bin": "x"}, "c": {"citation_bin": "y"}}
    items = [("a", 0, 0), ("a", 1, 1), ("b", 0, 0), ("b", 1, 1), ("c", 0, 0), ("c", 1, 1)]   # length order a, b, c
    assert pipeline.by_bins(items, papers) == [("a", 0, 0), ("a", 1, 1), ("c", 0, 0), ("c", 1, 1), ("b", 0, 0),
                                               ("b", 1, 1)]                       # grouping by bin would give a, b, c


def test_by_bins_takes_the_bins_in_the_order_of_their_first_paper_so_the_longest_prompt_stays_first():
    papers = {"a": {"citation_bin": "y"}, "b": {"citation_bin": "y"}, "c": {"citation_bin": "x"}}
    items = [("a", 0, 0), ("b", 0, 0), ("c", 0, 0)]                                       # length order a, b, c
    assert pipeline.by_bins(items, papers) == [("a", 0, 0), ("c", 0, 0), ("b", 0, 0)]   # bin-name order: c, a, b


def test_batch_order_bins_asks_every_question_once(tmp_path, make_group_run, tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-bins", [ANSWERS[2], ANSWERS[2], ANSWERS[2]])
    run = pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-bins", batch_order="bins"), model=tiny_model,
                              tokenizer=tokenizer)
    card = read_run_card(run)
    assert card["settings"]["batch_order"] == "bins" and card["written"] == card["expected"] == {"choose": 9}
    assert sorted((r["paper_id"], r["order"]) for r in iter_choices(f"choose/{run.name}")) == \
        sorted((pid, k) for pid in ids for k in range(3))


def test_names_with_a_top_k_shows_only_the_top_people_of_the_rule(tmp_path, make_group_run, tiny_model, tokenizer):
    answers = [["A. One; B. Two", "A. One; C. Three", "A. One; B. Two; D. Four"]] * 2    # One 3 answers, Two 2, others 1
    group_run, ids = make_group_run("ch-topk", answers, people_rankings=("answer_count", "total_probability"))
    run = pipeline.run_choose(_exp(tmp_path, group_run, "names", tag="ch-topk", options=2, rule="answer_count"),
                              model=tiny_model, tokenizer=tokenizer)
    rows = list(iter_choices(f"choose/{run.name}"))
    assert {r["paper_id"] for r in rows} == set(ids[:2]) and all(r["n_options"] == 2 for r in rows)
    assert all(sorted(r["shown"]) == [0, 1] for r in rows)                   # persons 0 (One) and 1 (Two), shuffled
    s = read_run_card(run)["settings"]
    assert (s["options"], s["rule"]) == (2, "answer_count")


def test_names_with_a_rule_the_step2_run_did_not_rank_its_people_by_is_refused(tmp_path, make_group_run, tiny_model,
                                                                              tokenizer):
    group_run, _ = make_group_run("ch-norule", ANSWERS, rankings=("count_then_names", "total_probability"))
    with pytest.raises(UpstreamError):          # the run ranked its LISTS by total_probability, its people by answer_count
        pipeline.run_choose(_exp(tmp_path, group_run, "names", tag="ch-norule", options=2, rule="total_probability"),
                            model=tiny_model, tokenizer=tokenizer)
    assert not list(runs_dir("choose").glob("*_ch-norule"))


def test_several_experiment_files_run_one_after_another_with_the_model_loaded_once(tmp_path, make_group_run, monkeypatch,
                                                                                   tiny_model, tokenizer):
    from gen_select.common import answer_run
    group_run, _ = make_group_run("ch-many", ANSWERS)
    loads = []
    monkeypatch.setattr(answer_run, "load_model", lambda hf_id: loads.append(hf_id) or (tiny_model, tokenizer))
    exps = [_exp(tmp_path, group_run, "lists", tag="ch-many-lists"), _exp(tmp_path, group_run, "names", tag="ch-many-names")]
    runs = pipeline.run_choose_many(exps)
    assert [r.name.split("_")[-1] for r in runs] == ["ch-many-lists", "ch-many-names"]          # the order given
    assert len(loads) == 1                                              # the second run got the first run's model
    for run, question in zip(runs, ("lists", "names")):
        card = read_run_card(run)
        assert card["status"] == "complete" and card["written"] == {"choose": _expected_rows(group_run, question)}
        assert card["settings"]["question"] == question
    before = [sha256_file(r / "choices.jsonl.gz") for r in runs]
    assert pipeline.run_choose_many(exps) == runs                       # both complete: passed over ...
    assert len(loads) == 1 and before == [sha256_file(r / "choices.jsonl.gz") for r in runs]   # ... nothing loaded


def test_several_experiment_files_must_name_one_run_each_and_take_no_tag(tmp_path, make_group_run, tiny_model, tokenizer):
    group_run, _ = make_group_run("ch-many-bad", ANSWERS)
    lists, names = _exp(tmp_path, group_run, "lists", tag="ch-bad"), _exp(tmp_path, group_run, "names", tag="ch-bad")
    other = tmp_path / "choose_names_2.yaml"                            # a second run of its own, for the --tag case
    other.write_text(names.read_text(encoding="utf-8").replace('"ch-bad"', '"ch-bad-2"'), encoding="utf-8")
    for exps, tag in (([lists, names], None), ([lists, lists], None), ([], None), ([lists, other], "one-tag")):
        with pytest.raises(ConfigError):
            pipeline.run_choose_many(exps, tag=tag, model=tiny_model, tokenizer=tokenizer)
    assert not list(runs_dir("choose").glob("*_ch-bad*")) and not list(runs_dir("choose").glob("*_one-tag"))

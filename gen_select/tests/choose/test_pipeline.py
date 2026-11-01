"""pipeline.py, end to end on a tiny Step 2 run (paper 0: no list, no person; paper 1: one list of two people; paper 2:
three lists of four people): the orders planned from the Step 2 run alone (lists 3 rows, names 2 + 3), every row's
numbers tied to the options it showed (a scripted answer that names one option's text must pick that option in every
rotation), the picks per paper, a resume after a stopped batch, and the refusals: a misspelt key, an options setting
the question does not take, a Step 2 run that is incomplete or does not fit, a plan with no question, a row that is
not the step's columns. The tiny random Qwen3 model is passed everywhere, never the real one."""

import json
import re

import pytest

pytest.importorskip("torch")

from gen_select.choose import pipeline  # noqa: E402
from gen_select.choose.numbered import numbered_options, rotated  # noqa: E402
from gen_select.choose.questions import QUESTIONS  # noqa: E402
from gen_select.choose.results import iter_choices, iter_picks  # noqa: E402
from gen_select.common.rows import RowSchemaError  # noqa: E402
from gen_select.group.results import iter_groups  # noqa: E402
from shared_core.common.config import ConfigError, runs_dir  # noqa: E402
from shared_core.common.files import sha256_file  # noqa: E402
from shared_core.common.runs import RunConfigError, UpstreamError, read_run_card, resolve_run  # noqa: E402
from shared_core.llm.generation import Generated  # noqa: E402

ANSWERS = [["I do not know."] * 3, ["A. One; B. Two"] * 3, ["A. One", "C. Three", "D. Four; E. Five"]]


def _exp(tmp_path, group_run, question="lists", **change):
    f = tmp_path / f"choose_{question}.yaml"
    f.write_text(json.dumps({"description": "d", "step": "choose", "model": "qwen3-32b", "tag": f"ch-{question}",
                             "group_run": group_run, "question": question, "options": "all", "rule": None,
                             "papers": "papers_9108.csv", "n_orders": 3, "batch_size": 2,
                             "max_new_tokens": 4, **change}), encoding="utf-8")
    return f


def _scripted(targets, none=False):
    """A generate_batch that answers each question with the numbers of the options whose text is in ``targets`` (as
    read from the question's own numbered lines), or "none" when ``none`` and no option is a target."""
    def generate(model, tokenizer, prompts, max_new_tokens=None, batch_size=8):
        out = []
        for p in prompts:
            asked = p.rsplit("Now, answer the following question:", 1)[1]
            nums = [m[0] for m in re.findall(r"^(\d+): (.*)$", asked, re.M) if m[1] in targets]
            out.append(Generated(", ".join(nums) if nums else ("none" if none else "?"), [], "stop", 0))
        return out
    return generate


def test_lists_end_to_end_on_the_tiny_model(tmp_path, make_group_run, tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-e2e", ANSWERS)
    run = pipeline.run_choose(_exp(tmp_path, group_run), model=tiny_model, tokenizer=tokenizer)
    choices = list(iter_choices(f"choose/{run.name}"))
    assert [(r["paper_id"], r["order"], r["shift"]) for r in choices] == [(ids[2], k, k) for k in range(3)]
    assert [r["shown"] for r in choices] == [rotated([0, 1, 2], s) for s in range(3)]    # list_id order, rotated
    for r in choices:                                                  # whatever the random model wrote, read as decided
        assert (r["numbers"], r["out_of_range"]) == QUESTIONS["lists"].parse(r["generated_text"], 3)
        assert r["chosen"] == (None if r["numbers"] is None else [r["shown"][x - 1] for x in r["numbers"]])
    picks = {p["paper_id"]: p for p in iter_picks(f"choose/{run.name}")}
    assert (picks[ids[0]]["asked"], picks[ids[0]]["pick"], picks[ids[0]]["pick_by"]) == (False, None, "no_options")
    assert (picks[ids[1]]["asked"], picks[ids[1]]["pick"], picks[ids[1]]["pick_by"]) == (False, 0, "only_option")
    assert picks[ids[2]]["asked"] and picks[ids[2]]["n_orders"] == 3 and picks[ids[2]]["options"] == [0, 1, 2]
    card = read_run_card(run)
    assert card["written"] == card["expected"] == {"choose": 3}
    assert card["settings"]["prompt_sha256"] == sha256_file(QUESTIONS["lists"].PROMPT_FILE)
    assert (card["settings"]["question"], card["settings"]["options"], card["settings"]["n_orders"]) == ("lists", "all", 3)
    assert sorted(f.name for f in run.iterdir() if "jsonl" in f.name) == ["choices.jsonl.gz", "picks.jsonl.gz"]


def test_a_scripted_lists_answer_picks_the_same_list_in_every_rotation(tmp_path, make_group_run, monkeypatch,
                                                                        tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-lists-script", ANSWERS)
    shown = {g["paper_id"]: {lst["shown_text"]: lst["list_id"] for lst in g["lists"]} for g in iter_groups(group_run)}
    monkeypatch.setattr(pipeline, "generate_batch", _scripted({"C. Three"}))
    run = pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-lists-script"), model=tiny_model, tokenizer=tokenizer)
    want = shown[ids[2]]["C. Three"]
    assert [r["chosen"] for r in iter_choices(f"choose/{run.name}")] == [[want]] * 3
    pick = {p["paper_id"]: p for p in iter_picks(f"choose/{run.name}")}[ids[2]]
    assert (pick["pick"], pick["pick_by"], pick["votes"][pick["options"].index(want)]) == (want, "majority", 3)

    # always answering "1" chooses another list in each rotation: 1 vote each, no majority, no pick
    monkeypatch.setattr(pipeline, "generate_batch", lambda m, t, prompts, **k: [Generated("1", [], "stop", 0)] * len(prompts))
    run = pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-lists-first"), model=tiny_model, tokenizer=tokenizer)
    pick = {p["paper_id"]: p for p in iter_picks(f"choose/{run.name}")}[ids[2]]
    assert (pick["votes"], pick["pick"], pick["pick_by"]) == ([1, 1, 1], None, "no_majority")


def test_a_scripted_names_answer_picks_its_people_and_none_picks_nobody(tmp_path, make_group_run, monkeypatch,
                                                                        tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-names", ANSWERS)
    people = {g["paper_id"]: {p["name"]: p["person"] for p in g["people"]} for g in iter_groups(group_run)}
    monkeypatch.setattr(pipeline, "generate_batch", _scripted({"D. Four", "E. Five"}, none=True))
    run = pipeline.run_choose(_exp(tmp_path, group_run, "names", max_new_tokens=16), model=tiny_model,
                              tokenizer=tokenizer)
    rows = list(iter_choices(f"choose/{run.name}"))
    assert [(r["paper_id"], r["order"]) for r in rows] == [(ids[1], 0), (ids[1], 1)] + [(ids[2], k) for k in range(3)]
    assert read_run_card(run)["expected"] == {"choose": 5}
    assert all(r["numbers"] == [] and r["chosen"] == [] for r in rows[:2])               # "none"
    picks = {p["paper_id"]: p for p in iter_picks(f"choose/{run.name}")}
    assert (picks[ids[0]]["pick"], picks[ids[0]]["pick_by"]) == (None, "no_options")
    assert (picks[ids[1]]["pick"], picks[ids[1]]["n_orders"], picks[ids[1]]["votes"]) == ([], 2, [0, 0])
    want = sorted([people[ids[2]]["D. Four"], people[ids[2]]["E. Five"]])
    assert sorted(picks[ids[2]]["pick"]) == want and picks[ids[2]]["options"] == sorted(people[ids[2]].values())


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
    assert len((run / "choices.jsonl").read_text(encoding="utf-8").splitlines()) == 1     # batch 0 only
    monkeypatch.setattr(pipeline, "generate_batch", real)
    pipeline.run_choose(exp, model=tiny_model, tokenizer=tokenizer)
    keys = [(r["paper_id"], r["order"], r["batch_index"]) for r in iter_choices(f"choose/{run.name}")]
    assert keys == [(ids[1], 0, 0), (ids[1], 1, 1), (ids[2], 0, 2), (ids[2], 1, 3), (ids[2], 2, 4)]


@pytest.mark.parametrize("change", [{"n_order": 3}, {"options": 4}, {"rule": "count_then_names"},
                                    {"question": "people"}, {"n_orders": 0}])
def test_a_misspelt_key_or_a_setting_the_question_does_not_take_is_refused(tmp_path, change, tiny_model, tokenizer):
    exp = json.loads(_exp(tmp_path, "group/x", "names").read_text(encoding="utf-8"))
    if "n_order" in change:
        exp.pop("n_orders")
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


def test_the_prompt_shows_the_rotated_options(tmp_path, make_group_run, monkeypatch, tiny_model, tokenizer):
    group_run, ids = make_group_run("ch-prompt", ANSWERS)
    seen = []
    monkeypatch.setattr(pipeline, "generate_batch",
                        lambda m, t, prompts, **k: seen.extend(prompts) or [Generated("1", [], "stop", 0)] * len(prompts))
    run = pipeline.run_choose(_exp(tmp_path, group_run, tag="ch-prompt"), model=tiny_model, tokenizer=tokenizer)
    text = {lst["list_id"]: lst["shown_text"] for g in iter_groups(group_run) if g["paper_id"] == ids[2]
            for lst in g["lists"]}
    for prompt, row in zip(seen, iter_choices(f"choose/{run.name}")):
        asked = prompt.rsplit("Now, answer the following question:", 1)[1]
        assert asked.split("?\n", 1)[1].startswith(numbered_options([text[i] for i in row["shown"]]) + "\nAnswer:")

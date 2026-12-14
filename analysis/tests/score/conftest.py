"""What the score tests share: the list question and the names question asked on the six papers of
common/starts_runs.py, and the experiment file a test writes."""

import json

import pytest
from starts_runs import IDS, INPUT, label

# The list question, two orders: {paper: [its options' names]}; and what the model wrote in each order.
OPTIONS = {"p1": [["Zed Nobody", "Ann Lee"], ["Ann Lee", "Bo Park"]], "p2": [["Max Other"], ["Eve Stone"]],
           "p3": [["Flo Ward", "Gus Hill"], ["Ned Stray"]], "p4": [["Pat Guess"]],              # p4: one option, not asked
           "p5": [["Ivy Chen", "Jo Kim"], ["Ivy Chen"]], "p6": [["Lou Reed"], ["Kay Moss"]]}
# order 0 shows the options as numbered (number k = option k), order 1 rotated by one (number 1 = option 2).
WRITTEN = {"p1": ["2", "1"],            # option 2 twice: Ann Lee; Bo Park
           "p2": ["1", "7"],            # option 1 (Max Other), then no number of the question: the empty answer
           "p3": ["1", "2"],            # option 1, then number 2 of the rotated order: option 1 again
           "p5": ["2", "2"],            # option 2 (Ivy Chen), then option 1 (Ivy Chen; Jo Kim)
           "p6": ["2", "1"]}            # option 2 twice: Kay Moss
SHOWN = {pid: [1, 2] for pid in WRITTEN}

LIST = "Ann Lee; Bo Park; Zed Nobody"
SECOND_THOUGHT = f"{LIST}\n\nHowever, given the instruction, the answer is:\n\nAnn Lee"
THEN_NONE = "Max Other; Eve Stone\n\nHowever, the correct response is:\n\nnone"
CUT_IN_EXPLANATION = "Ivy Chen; Jo Kim\n\nHowever, to adhere to the instruction, I will list only the names"
# The names question, two orders a paper; p4 has no name to show and was not asked.
REPLIES = {"p1": [LIST, SECOND_THOUGHT], "p2": [THEN_NONE, "Eve Stone"], "p3": ["Answer: Flo Ward; Gus Hill", "none"],
           "p5": [(CUT_IN_EXPLANATION, "length"), ("Ivy Chen; Jo Ki", "length")], "p6": ["Kay Moss; Kay Moss", "Lou Reed"]}
LABELS = [label("p1", 1, SECOND_THOUGHT, 3), label("p2", 0, THEN_NONE, "none"),
          label("p5", 0, CUT_IN_EXPLANATION, 1, cut_before_final=True, finish_reason="length")]
GREEDY_72B = {"p1": ("Ann Lee; Bo Park", "stop"), "p2": ("none", "stop"), "p3": ("Ned Stray", "stop"), "p4": ("Hal Young", "stop"),
              "p5": ("Ivy Chen; Jo K", "length"), "p6": ("Answer: Kay Moss", "stop")}

SOURCE = {"folder": "starts_choice", "inputs": [INPUT], "shards": 3, "read_shards": "all"}
LISTS_SOURCE = {"kind": "starts_lists", **SOURCE, "choose_tag": "c", "lists_tag": "l"}
NAMES_SOURCE = {"kind": "starts_names", **SOURCE, "choose_tag": "n", "labels_tag": "t"}
EXP = dict(description="d", step="score", model="qwen3-32b", tag="s", source=LISTS_SOURCE, baseline={"kind": "inputs"}, papers="all",
           bootstrap_n=100, bootstrap_level=0.95, seed=3)


@pytest.fixture
def make_exp(tmp_path):
    def make(**change):
        f = tmp_path / f"score_{len(list(tmp_path.glob('score_*')))}.yaml"
        f.write_text(json.dumps({k: v for k, v in {**EXP, **change}.items() if v is not None}), encoding="utf-8")
        return f
    return make


@pytest.fixture
def asked_lists(starts):
    """``ask(model="qwen3-32b", **choose)``: the lists run (tag l) and the choose shards of the list question (tag c)."""
    def ask(model="qwen3-32b", answer_runs=None, **choose):
        lists = starts.lists("l", OPTIONS, model=model, answer_runs=answer_runs)
        return lists, starts.choose("c", 3, WRITTEN, "lists", lists, model=model, shown=SHOWN, **choose)
    return ask


@pytest.fixture
def asked_names(starts):
    """``ask(model="qwen3-32b", labels=LABELS, **choose)``: the lists and people runs the names came from, the choose
    shards of the names question (tag n) and the readers' labels run (tag t)."""
    def ask(model="qwen3-32b", labels=LABELS, answer_runs=None, **choose):
        people = starts.people("o", starts.lists("l", OPTIONS, model=model, answer_runs=answer_runs), model=model)
        runs = starts.choose("n", 3, REPLIES, "people", people, model=model, **choose)
        return people, runs, (starts.labels("t", labels, model=model) if labels is not None else None)
    return ask


assert IDS == ["p1", "p2", "p3", "p4", "p5", "p6"]

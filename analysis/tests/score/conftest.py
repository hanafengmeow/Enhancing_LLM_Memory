"""What the score tests share: the list question and the names question asked on the six papers of
common/starts_runs.py, the experiment file a test writes, and a select run of the recognition schemes (``select``:
starts_choice.select.results.load_predictions replaced by a function that hands over a card and the per-paper
predictions, and checks that it is called inside ``reading("starts_choice")``) with the pool it was made from."""

import json
import os

import pytest
from shared_core.common.config import EXPERIMENT_ENV
from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError
from starts_choice.people.results import NAME_SEPARATOR
from starts_runs import IDS, INPUT, PAPERS, label

from analysis.score.sources import recognition_select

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


# A select run of the recognition schemes on the six papers, and the pool (people run) it selected from.
REF, REF_72B = "select/2026-12-17_qwen3-32b_binary-k8-v1", "select/2026-12-17_qwen2.5-72b_binary-k8-v1"
POOL, POOL_72B = "people/2026-12-09_qwen3-32b_o", "people/2026-12-09_qwen2.5-72b_o"
SELECT_SPEC = {"folder": "starts_choice", "inputs": [INPUT], "select_run": REF, "pools": {"qwen3-32b": [POOL], "qwen2.5-72b": [POOL_72B]}}
SELECT_SOURCE = {"kind": "recognition_select", **SELECT_SPEC}
# What the selection picked per paper: (candidate id, its spelling), in option order. True authors (starts_runs.PAPERS):
# p1 Ann Lee, Bo Park, Cy Diaz, Di Evans; p2 Eve Stone; p3 Flo Ward, Gus Hill; p4 Hal Young; p5 Ivy Chen, Jo Kim; p6 Kay Moss.
SELECTED = {"p1": [(2, "Ann Lee"), (5, "Bo Park")], "p2": [], "p3": [(1, "Gus Hill")], "p4": [(3, "Hal Young")],
            "p5": [(1, "Ivy Chen"), (2, "Zed Nobody")], "p6": [(1, "Kay Moss")]}


def predictions(selected=SELECTED, **change) -> dict:
    """The per-paper predictions of a select run as starts_choice.select.results.load_predictions returns them (its
    PREDICTION_COLUMNS but paper_id): part, author block, fold (tune papers only), tau, the pool's options, the selected
    ids, their spellings, the serialised text, the names read with another text; ``change``: {paper: {field: value}}."""
    out = {}
    for pid, _bin, block, _group, part, *_ in PAPERS:
        picks = selected[pid]
        out[pid] = {"part": part, "block_id": block, "fold": 1 if part == "tune" else None, "tau": 0.5, "n_options": 9,
                    "selected": [i for i, _ in picks], "names": [n for _, n in picks], "text": NAME_SEPARATOR.join(n for _, n in picks),
                    "changed": [], **change.get(pid, {})}
    return out


@pytest.fixture
def select(starts, monkeypatch):
    """``make(preds=None, model="qwen3-32b", pool_run=POOL, sha=None, ref=REF, status="complete")``: a select run
    ``ref`` (load_predictions replaced) whose card names ``model``, ``pool_run`` and the input files' sha256; returns
    the references read."""
    calls = []

    def make(preds=None, model="qwen3-32b", pool_run=POOL, sha=None, ref=REF, status="complete"):
        card = {"run_id": ref.split("/", 1)[1], "status": status,
                "settings": {"model": model, "pool_run": pool_run, "papers_sha256": sha or starts.sha}}
        preds = predictions() if preds is None else preds

        def fake(r):
            assert os.environ[EXPERIMENT_ENV] == "starts_choice"            # read through starts_choice's loader only
            calls.append(str(r))
            if str(r) != ref:
                raise UpstreamError(f"{r}: no complete select run there")
            return {"card": card, "predictions": preds}
        monkeypatch.setattr(recognition_select, "load_predictions", fake)
        return calls
    return make


def pool(starts, model="qwen3-32b", answer_runs=None) -> str:
    """The lists and people runs of a pool (the people run is tagged o); returns the people run's reference."""
    return starts.people("o", starts.lists("l", OPTIONS, model=model, answer_runs=answer_runs), model=model)


def regold(starts, **gold):
    """Rewrite the input file with other true authors for some papers (before the pool runs are written)."""
    path = starts.inputs / INPUT
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r["gold"]["authors"] = gold.get(r["paper_id"], r["gold"]["authors"])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    starts.sha = [sha256_file(path)]


assert IDS == ["p1", "p2", "p3", "p4", "p5", "p6"]

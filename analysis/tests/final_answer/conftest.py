"""What the final_answer tests share: the replies of the names question on the six papers (two orders each), with the
kinds of extra text the readers get, and the experiment file a test writes."""

import json

import pytest
from starts_runs import INPUT

LIST = "Ann Lee; Bo Park; Cy Diaz"
SECOND_THOUGHT = f"{LIST}\n\nHowever, given the instruction, the answer is:\n\nAnn Lee"
THEN_NONE = f"{LIST}\n\nHowever, the correct response is:\n\nnone"
CUT_IN_EXPLANATION = (f"{LIST}\n\nHowever, to adhere to the instruction, I will list only the names", "length")
NEXT_LINE = "Flo Ward; Vic Marino (not in the list)  \nAnswer: Flo Ward"
# paper -> its two replies; in the readers' scope: p1 order 1, p2 order 0, p3 order 0, p5 orders 0 and 1 (items 0..4)
REPLIES = {"p1": [LIST, SECOND_THOUGHT], "p2": [THEN_NONE, "none"], "p3": [NEXT_LINE, "Answer: Flo Ward; Gus Hill"],
           "p4": ["none", ("Hal Young; Pat Gue", "length")], "p5": [CUT_IN_EXPLANATION, "Ivy Chen; none"], "p6": ["Kay Moss", "Lou Reed"]}
IN_SCOPE = [("p1", 1), ("p2", 0), ("p3", 0), ("p5", 0), ("p5", 1)]
GOOD = [{"item": 0, "final": 3, "cut_before_final": False}, {"item": 1, "final": "none", "cut_before_final": False},
        {"item": 2, "final": 2, "cut_before_final": False}, {"item": 3, "final": 1, "cut_before_final": True},
        {"item": 4, "final": "none", "cut_before_final": False}]
EXP = dict(description="d", step="final_answer", model="qwen3-32b", tag="t", folder="starts_choice", inputs=[INPUT], choose_tag="n",
           shards=3, read_shards="all", batch_size=2)


@pytest.fixture
def make_exp(tmp_path):
    def make(**change):
        f = tmp_path / f"final_answer_{len(list(tmp_path.glob('final_answer_*')))}.yaml"
        f.write_text(json.dumps({k: v for k, v in {**EXP, **change}.items() if v is not None}), encoding="utf-8")
        return f
    return make


@pytest.fixture
def write_labels():
    """``write(folder, lines, batch_size=2)``: the readers' label files of an export folder, the lines by their item."""
    def write(folder, lines, batch_size=2):
        for n in range((len(GOOD) + batch_size - 1) // batch_size):
            mine = [line for line in lines if (line["item"] if isinstance(line, dict) else -1) // batch_size == n]
            (folder / f"labels_{n:03d}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in mine), encoding="utf-8")
    return write

"""What the choose tests share: the experiment file a test writes, and a lists run to ask about."""

import json

import pytest

CHOOSE = dict(description="test", step="choose", model="qwen3-32b", tag="c", papers=["papers_tune.jsonl"], options_step="lists",
              options_tag="l", prompt="mc_choose_lists_v2.txt", n_orders=2, answer_max_new_tokens=3, second_digits="leading",
              first_words=[], seed=11, batch_size=4)


@pytest.fixture
def choose_exp(tmp_path):
    def write(name="choose_c.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**CHOOSE, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


@pytest.fixture
def listed(judged, lists_exp):
    """``lists(**judge)``: a complete lists run (tag l) on the copied data root, after a fake judge run; its folder."""
    from starts_choice.lists.pipeline import run_lists

    def lists(**judge):
        judged(**judge)
        return run_lists(lists_exp())
    return lists

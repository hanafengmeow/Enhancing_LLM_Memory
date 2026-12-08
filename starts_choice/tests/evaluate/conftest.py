"""What the evaluate tests share: the experiment file a test writes."""

import json

import pytest

EVALUATE = dict(description="test", step="evaluate", model="qwen3-32b", tag="e", papers=["papers_tune.jsonl"], lists_tag="l",
                choose_tag="c", shards=2, bootstrap_n=100, bootstrap_seed=3, bootstrap_level=0.95, workers=1)
CHOOSE = dict(description="test", step="choose", model="qwen3-32b", tag="c", papers=["papers_tune.jsonl"], options_step="lists",
              options_tag="l", prompt="mc_choose_lists_v2.txt", n_orders=2, answer_max_new_tokens=3, second_digits="leading",
              first_words=[], seed=11, batch_size=4)


@pytest.fixture
def evaluate_exp(tmp_path):
    def write(name="evaluate_e.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**EVALUATE, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


@pytest.fixture
def chosen(judged, lists_exp, tmp_path, tokenizer, tiny_model):
    """``choose(**judge)``: a judge run, the lists run (tag l) and the two choose shards (tag c) on the copied data
    root; ``(the lists run, [the two choose runs])``."""
    from starts_choice.choose.pipeline import run_choose
    from starts_choice.lists.pipeline import run_lists

    def choose(**judge):
        judged(**judge)
        lists = run_lists(lists_exp())
        f = tmp_path / "exp" / "choose_c.yaml"
        f.write_text(json.dumps(CHOOSE), encoding="utf-8")
        return lists, [run_choose(f, shard=(i, 2), model=tiny_model, tokenizer=tokenizer) for i in (1, 2)]
    return choose

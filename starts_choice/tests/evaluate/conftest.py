"""What the evaluate tests share: the experiment file a test writes; the chain judge -> lists -> choose on the
``answered`` runs (Qwen3-32B, the model whose greedy answer the input files store) and on hand-written starts answer
runs of another model, whose candidate 0 is that model's own greedy answer."""

import json
from pathlib import Path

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


MORE = ("Quin Wrong", "Ann Lee; Eve Stone")                             # candidates 1 and 2 of every paper


def write_answer_runs(model: str, tag: str, greedy: dict, ranks: dict | None = None) -> list[Path]:
    """Two complete starts answer runs (shards 1 and 2 of 2: p1, p3, p5 and p2, p4, p6) of ``model``, written by hand in
    the test's data root: candidate 0 of a paper is ``greedy[paper]`` (text, finish reason) with a start of rank
    ``ranks.get(paper, 1)``, candidates 1 and 2 are MORE (ranks 2 and 3)."""
    from shared_core.common.config import path
    from shared_core.common.files import sha256_file
    from shared_core.common.runs import COMPLETE, new_run_dir, write_run_card
    ids = ["p1", "p2", "p3", "p4", "p5", "p6"]
    sha = [sha256_file(path("data") / "inputs" / "papers_tune.jsonl")]
    runs = []
    for k in (1, 2):
        mine = ids[k - 1::2]
        rows = [{"paper_id": pid, "pool": "starts", "candidate": i, "text": text, "finish_reason": finish,
                 "start": {"token_id": 100 + i, "text": text.split()[0], "logp": -1.0 - i,
                           "rank": (ranks or {}).get(pid, 1) if i == 0 else i + 1}}
                for pid in mine for i, (text, finish) in enumerate([greedy[pid], *((t, "stop") for t in MORE)])]
        d = new_run_dir("answer", model, f"{tag}-s{k}of2")
        (d / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        write_run_card(d, status=COMPLETE, written={"papers": len(mine), "candidates": len(rows)},
                       settings={"model": model, "pool": "starts", "n_candidates": 3, "papers_sha256": sha, "limit": None,
                                 "shard": {"k": k, "n": 2}, "n_papers": len(mine)})
        runs.append(d)
    return runs


@pytest.fixture
def chosen_other(judged, lists_exp, copy_root, tmp_path, tokenizer, tiny_model):
    """``choose(model, greedy, ranks=None)``: ``model``'s hand-written answer runs (tag s; ``greedy`` and ``ranks`` as in
    write_answer_runs), then a judge run, the lists run (tag l) and the two choose shards (tag c) of that model on them;
    ``(the answer runs, the lists run, [the two choose runs])``."""
    from starts_choice.choose.pipeline import run_choose
    from starts_choice.lists.pipeline import run_lists

    def choose(model, greedy, ranks=None):
        answers = write_answer_runs(model, "s", greedy, ranks)
        judged(model=model, answer_tag="s")
        lists = run_lists(lists_exp("lists_o.yaml", model=model, answer_tag="s"))
        f = tmp_path / "exp" / "choose_o.yaml"
        f.write_text(json.dumps({**CHOOSE, "model": model}), encoding="utf-8")
        return answers, lists, [run_choose(f, shard=(i, 2), model=tiny_model, tokenizer=tokenizer) for i in (1, 2)]
    return choose

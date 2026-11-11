"""pipeline.py, end to end on the tiny model: a Step 2 run with a paper of no list, one of one list and one of three
lists gives 3 answered orders (the three-list paper's rotations), every order recorded with its letters, shown list
ids, letter probabilities and greedy answer, and one pick row per paper; a Step 2 run of another rule, model or
papers file is refused before any folder is made."""

import json

import pytest

pytest.importorskip("torch")

from gen_select.group import pipeline as group_pipeline  # noqa: E402
from gen_select.sample.results import SAMPLES_FILE  # noqa: E402
from gen_select.select import pipeline  # noqa: E402
from gen_select.group.results import iter_groups  # noqa: E402
from gen_select.select.question import PROMPT_FILE, orders, question_prompt  # noqa: E402
from shared_core.llm.scoring import letter_token_ids  # noqa: E402
from gen_select.select.results import iter_choices, iter_picks  # noqa: E402
from shared_core.authorship.papers import load_papers  # noqa: E402
from shared_core.common.config import path, runs_dir  # noqa: E402
from shared_core.common.files import compress_jsonl, sha256_file  # noqa: E402
from shared_core.common.runs import UpstreamError, read_run_card, write_run_card  # noqa: E402
import torch  # noqa: E402

def _papers():
    return path("data") / "inputs" / "papers_9108.csv"


ANSWERS = [["I do not know."] * 3, ["A. One; B. Two"] * 3, ["A. One", "C. Three", "D. Four; E. Five"]]


def _group_run(tmp_path, name, model="qwen3-32b", papers_sha256=None):
    """A sample run (3 papers x 3 answers) and its Step 2 run (rule count_then_names, k 3)."""
    ids = [p["paper_id"] for p in load_papers(_papers())][:3]
    d = runs_dir("sample") / name
    d.mkdir(parents=True)
    rows = [{"paper_id": pid, "sample_index": j, "batch_index": 0, "batch_seed": 0, "text": t, "finish_reason": "stop",
             "n_tokens": 3, "token_ids": [1], "token_logp": [-1.0], "end_logp": None}
            for pid, texts in zip(ids, ANSWERS) for j, t in enumerate(texts)]
    (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    compress_jsonl(d / SAMPLES_FILE)
    write_run_card(d, status="complete", settings={"model": model, "n_samples": 3, "n_papers": 3,
                                                   "papers_sha256": papers_sha256 or sha256_file(_papers())})
    f = tmp_path / f"group_{name}.yaml"
    f.write_text(json.dumps({"description": "d", "step": "group", "model": model, "tag": name,
                             "sample_run": f"sample/{name}", "k": 3, "rankings": ["count_then_names"],
                             "people_rankings": []}), encoding="utf-8")
    return f"group/{group_pipeline.run_group(f).name}", ids


def _exp(tmp_path, group_run, **change):
    f = tmp_path / "select_test.yaml"
    f.write_text(json.dumps({"description": "d", "step": "select", "model": "qwen3-32b", "tag": "sel",
                             "group_run": group_run, "rule": "count_then_names", "papers": "papers_9108.csv",
                             "n_options": 4, "batch_size": 2, "max_new_tokens": 3, "top_tokens": 5, **change}),
                 encoding="utf-8")
    return f


def test_every_order_of_every_question_is_answered_and_each_paper_gets_its_picks(tmp_path, tiny_model, tokenizer):
    group_run, ids = _group_run(tmp_path, "e2e")
    run = pipeline.run_select(_exp(tmp_path, group_run), model=tiny_model, tokenizer=tokenizer)
    choices = list(iter_choices(f"select/{run.name}"))
    assert [(r["paper_id"], r["order"]) for r in choices] == [(ids[2], k) for k in range(3)]
    options = [r["shown"] for r in choices]
    assert options == [[options[0][i] for i in order] for order in orders(3)]          # rotations of one option list
    assert all(r["letters"] == ["A", "B", "C"] and set(r["letter_probs"]) == {"A", "B", "C"} for r in choices)
    assert all(r["letter_mass"] == pytest.approx(sum(r["letter_probs"].values())) for r in choices)
    picks = {p["paper_id"]: p for p in iter_picks(f"select/{run.name}")}
    assert (picks[ids[0]]["options"], picks[ids[0]]["pick_prob"]) == ([], None)            # no list
    assert not picks[ids[1]]["asked"] and picks[ids[1]]["pick_prob"] == picks[ids[1]]["options"][0]   # one list
    assert picks[ids[2]]["asked"] and picks[ids[2]]["options"] == options[0] and picks[ids[2]]["pick_prob"] in options[0]
    # each row's numbers belong to the question its `shown` list ids make (prompt rebuilt, one forward pass alone)
    shown_text = {lst["list_id"]: lst["shown_text"] for g in iter_groups(group_run) if g["paper_id"] == ids[2]
                  for lst in g["lists"]}
    paper = {p["paper_id"]: p for p in load_papers(_papers())}[ids[2]]
    token_ids = letter_token_ids(tokenizer, "ABC")
    for r in choices:
        prompt = question_prompt(tokenizer, paper["title"], paper["year"], [shown_text[i] for i in r["shown"]])
        with torch.no_grad():
            ids_ = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
            probs = torch.softmax(tiny_model(input_ids=ids_).logits[0, -1].float(), dim=-1)
        for letter in "ABC":
            # the tiny model's letters differ by about 1e-4 (relative) between orders; one forward pass alone against
            # the batched one agrees to about 1e-7, so 1e-5 tells this question from another order's
            assert r["letter_probs"][letter] == pytest.approx(float(probs[token_ids[letter]].sum()), rel=1e-5)
        assert r["prob_letter"] == max(r["letter_probs"], key=r["letter_probs"].get)
    card = read_run_card(run)
    assert card["written"] == card["expected"] == {"select": 3}
    assert card["settings"]["prompt_sha256"] == sha256_file(PROMPT_FILE)
    assert sorted(f.name for f in run.iterdir() if "jsonl" in f.name) == ["choices.jsonl.gz", "picks.jsonl.gz"]


@pytest.mark.parametrize("case, change", [("rule", {"rule": "name_frequency"}), ("model", {}), ("papers", {})])
def test_a_step2_run_that_does_not_fit_is_refused_before_a_folder_is_made(tmp_path, case, change, tiny_model, tokenizer):
    group_run, _ = _group_run(tmp_path, f"sel-bad-{case}", model="qwen3-8b" if case == "model" else "qwen3-32b",
                              papers_sha256="0" * 64 if case == "papers" else None)
    with pytest.raises(UpstreamError):
        pipeline.run_select(_exp(tmp_path, group_run, tag=f"sel-bad-{case}", model="qwen3-32b", **change),
                            model=tiny_model, tokenizer=tokenizer)      # never the real model, even if a check fails
    assert not list(runs_dir("select").glob(f"*_sel-bad-{case}"))


def test_a_run_stopped_after_one_batch_resumes_and_answers_every_order_once(tmp_path, tiny_model, tokenizer,
                                                                            monkeypatch):
    group_run, ids = _group_run(tmp_path, "resume")
    real, calls = pipeline.read_and_answer, []

    def stop_at_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "read_and_answer", stop_at_the_second_batch)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_select(_exp(tmp_path, group_run, tag="resume", batch_size=1), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "read_and_answer", real)        # not undo(): it would drop the data root too
    run = pipeline.run_select(_exp(tmp_path, group_run, tag="resume", batch_size=1), model=tiny_model,
                              tokenizer=tokenizer)
    assert sorted((r["paper_id"], r["order"]) for r in iter_choices(f"select/{run.name}")) == [(ids[2], k) for k in range(3)]

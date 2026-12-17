"""The answer step on the tiny random model and the real input files: one row per distinct text holding its
n_candidates candidates, each the forced start continued greedily (equal to forcing it by hand), its forward score a
teacher-forced pass over the tokens written, a stopped run continues to the same rows, shards cover the texts once,
and what is refused."""

import gzip
import json

import pytest

torch = pytest.importorskip("torch")

from shared_core.common.config import ConfigError                       # noqa: E402
from shared_core.common.runs import RunConfigError, read_run_card       # noqa: E402
from shared_core.llm.batching import token_ids                          # noqa: E402

from popqa.answer import pipeline                                        # noqa: E402
from popqa.answer.pipeline import run_answer                             # noqa: E402
from popqa.answer.results import ANSWER_COLUMNS, CANDIDATE_COLUMNS, CANDIDATES_FILE   # noqa: E402
from popqa.common import answer_run                                      # noqa: E402
from popqa.common.decoding import answer_starts, continue_rows, turn_end_id         # noqa: E402
from popqa.common.prompt import open_prompt                              # noqa: E402

SETTINGS = dict(description="test", step="answer", model="qwen3-32b", prompt="open_question.json", tag="a", n_candidates=3, batch_size=2,
                max_new_tokens=4)


def rows_of(run_dir):
    with gzip.open(run_dir / (CANDIDATES_FILE + ".gz"), "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


@pytest.fixture
def answer_exp(exp_file):
    return lambda **change: exp_file("answer_t.yaml", {**SETTINGS, **change})


def test_candidates_are_the_forced_starts_continued_greedily(inputs, answer_exp, tiny_model, tokenizer):
    rows = rows_of(run_answer(answer_exp(), limit=4, model=tiny_model, tokenizer=tokenizer))
    texts = answer_run.run_texts(4, None)
    assert [r["text_id"] for r in rows] == [t["text_id"] for t in texts]
    end = turn_end_id(tokenizer)
    for r, t in zip(rows, texts):
        assert set(r) == set(ANSWER_COLUMNS) and len(r["candidates"]) == 3
        prompt = token_ids(tokenizer, open_prompt(tokenizer, t["question"], "open_question.json"))
        assert r["prompt_tokens"] == len(prompt)
        starts = answer_starts(tiny_model, tokenizer, [prompt], 3, batch_size=1)[0]
        for j, (c, s) in enumerate(zip(r["candidates"], starts)):
            assert set(c) == set(CANDIDATE_COLUMNS) and c["candidate"] == j
            assert c["start"]["token_id"] == s["token_id"] and c["start"]["rank"] == s["rank"]
            assert c["start"]["logp"] == pytest.approx(s["logp"], abs=1e-4)
            alone = continue_rows(tiny_model, tokenizer, [prompt + [s["token_id"]]], 3, batch_size=1)[0]
            assert c["token_ids"] == [s["token_id"]] + alone.token_ids and c["n_tokens"] == len(c["token_ids"]) <= 4
            assert c["text"] == tokenizer.decode(c["token_ids"], skip_special_tokens=True)
            assert c["finish_reason"] == alone.finish_reason
            ids = prompt + c["token_ids"] + [end]
            with torch.no_grad():
                logp = tiny_model(input_ids=torch.tensor([ids])).logits[0].float().log_softmax(-1)
            want = [float(logp[len(prompt) - 1 + i, tok]) for i, tok in enumerate(c["token_ids"] + [end])]
            assert c["token_logps"] == pytest.approx(want, abs=1e-4)
        assert r["candidates"][0]["start"]["logp"] >= r["candidates"][-1]["start"]["logp"]


def test_a_stopped_run_continues_and_a_complete_one_is_left_alone(inputs, answer_exp, tiny_model, tokenizer, monkeypatch):
    full = rows_of(run_answer(answer_exp(tag="full"), limit=4, model=tiny_model, tokenizer=tokenizer))
    real, calls = pipeline.candidates_of, {"n": 0}

    def stop_at_the_second_batch(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("the job was killed")
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "candidates_of", stop_at_the_second_batch)
    with pytest.raises(RuntimeError, match="killed"):
        run_answer(answer_exp(tag="cut"), limit=4, model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "candidates_of", real)
    run = run_answer(answer_exp(tag="cut"), limit=4, model=tiny_model, tokenizer=tokenizer)
    resumed = rows_of(run)
    texts = lambda rows: [[c["token_ids"] for c in r["candidates"]] for r in rows]
    assert [r["text_id"] for r in resumed] == [r["text_id"] for r in full] and texts(resumed) == texts(full)
    monkeypatch.setattr(pipeline, "candidates_of", lambda *a, **k: pytest.fail("a complete run was answered again"))
    assert run_answer(answer_exp(tag="cut"), limit=4, model=tiny_model, tokenizer=tokenizer) == run
    assert read_run_card(run)["written"] == {"answer": 4}


def test_shards_hold_every_text_once(inputs, answer_exp, tiny_model, tokenizer):
    one = rows_of(run_answer(answer_exp(tag="one"), limit=4, model=tiny_model, tokenizer=tokenizer))
    shards = [rows_of(run_answer(answer_exp(tag="sh"), limit=4, shard=(k, 2), model=tiny_model, tokenizer=tokenizer))
              for k in (1, 2)]
    assert sorted(r["text_id"] for s in shards for r in s) == sorted(r["text_id"] for r in one)


def test_too_few_distinct_starts_is_refused(inputs, answer_exp, tiny_model, tokenizer, monkeypatch):
    monkeypatch.setattr(pipeline, "answer_starts", lambda m, t, rows, k, b: [[] for _ in rows])
    with pytest.raises(RunConfigError, match="fewer than 3 distinct first tokens"):
        run_answer(answer_exp(), limit=2, model=tiny_model, tokenizer=tokenizer)


@pytest.mark.parametrize("change,match", [({"max_new_tokens": 1}, "at least 2"), ({"n_candidates": 0}, "at least 1"),
                                          ({"step": "greedy"}, "answer"), ({"extra": 1}, "unknown keys")])
def test_a_bad_experiment_file_is_refused(inputs, answer_exp, change, match):
    with pytest.raises(ConfigError, match=match):
        run_answer(answer_exp(**change), limit=2)


def test_a_model_named_on_the_command_line_names_the_run_and_is_recorded(inputs, answer_exp, tiny_model, tokenizer):
    """As the greedy step: --model names the run folder and its settings, recorded as an override; K and every other
    setting stay the file's."""
    run = run_answer(answer_exp(), limit=2, shard=(1, 2), model_key="llama-3.1-8b", scope="all", model=tiny_model, tokenizer=tokenizer)
    card = read_run_card(run)
    assert run.name.endswith("_llama-3.1-8b_a-smoke2.shard1of2") and card["settings"]["model"] == "llama-3.1-8b"
    assert card["settings"]["n_candidates"] == 3 and card["model_override"] == {"file": "qwen3-32b", "command_line": "llama-3.1-8b"}
    plain = read_run_card(run_answer(answer_exp(), limit=2, shard=(1, 2), model=tiny_model, tokenizer=tokenizer))
    assert plain["settings"]["model"] == "qwen3-32b" and "model_override" not in plain


def test_the_script_passes_the_model_on(monkeypatch):
    from pathlib import Path
    import importlib.util
    f = Path(__file__).resolve().parents[2] / "scripts" / "answer" / "run.py"
    spec = importlib.util.spec_from_file_location("answer_run_script", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}
    monkeypatch.setattr(mod, "run_answer", lambda exp, **kw: seen.update(exp=exp, **kw))
    mod.main(["--exp", "answer_starts_all.yaml", "--model", "olmo-3.1-32b", "--scope", "popqa", "--shard=3/40"])
    assert seen["model_key"] == "olmo-3.1-32b" and seen["shard"] == (3, 40) and seen["scope"] == "popqa"


def test_the_popqa_scope_is_asked_and_recorded(inputs, answer_exp, tiny_model, tokenizer):
    run = run_answer(answer_exp(), limit=2, model_key="qwen3-14b", scope="popqa", model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["settings"]["scope"] == "popqa"
    assert [r["text_id"] for r in rows_of(run)] == [t["text_id"] for t in answer_run.run_texts(2, None, "popqa")]
    with pytest.raises(ConfigError, match="--scope"):
        run_answer(answer_exp(tag="a2"), limit=2, model_key="qwen3-14b", model=tiny_model, tokenizer=tokenizer)

"""The greedy step on the tiny random model and the real input files: one row per distinct text, the reply equal to
plain greedy decoding of popqa's open question, the forward score equal to a teacher-forced pass, a run that stops
continues to the same rows, a complete run is left alone, shards cover the texts once, and what is refused."""

import gzip
import json

import pytest

torch = pytest.importorskip("torch")

from shared_core.common.config import ConfigError                       # noqa: E402
from shared_core.common.runs import RunConfigError, read_run_card       # noqa: E402
from shared_core.llm.batching import token_ids                          # noqa: E402

from popqa.common import answer_run                                      # noqa: E402
from popqa.common.decoding import continue_rows, turn_end_id            # noqa: E402
from popqa.common.prompt import open_prompt                              # noqa: E402
from popqa.greedy import pipeline                                        # noqa: E402
from popqa.greedy.pipeline import run_greedy                             # noqa: E402
from popqa.greedy.results import GREEDY_COLUMNS, GREEDY_FILE             # noqa: E402

SETTINGS = dict(description="test", step="greedy", model="qwen3-32b", prompt="open_question.json", tag="g", batch_size=2, max_new_tokens=5)


def rows_of(run_dir):
    with gzip.open(run_dir / (GREEDY_FILE + ".gz"), "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


@pytest.fixture
def greedy_exp(exp_file):
    return lambda **change: exp_file("greedy_t.yaml", {**SETTINGS, **change})


def test_one_row_per_text_with_the_plain_greedy_reply_and_its_forward_score(inputs, greedy_exp, tiny_model, tokenizer):
    run = run_greedy(greedy_exp(), limit=5, model=tiny_model, tokenizer=tokenizer)
    rows = rows_of(run)
    texts = answer_run.run_texts(5, None)
    assert [r["text_id"] for r in rows] == [t["text_id"] for t in texts] and len(rows) == 5
    assert all(set(r) == set(GREEDY_COLUMNS) for r in rows)
    prompts = [token_ids(tokenizer, open_prompt(tokenizer, t["question"], "open_question.json")) for t in texts]
    plain = continue_rows(tiny_model, tokenizer, prompts, 5, batch_size=1)
    assert [(r["text"], r["token_ids"], r["finish_reason"]) for r in rows] == [(g.text, g.token_ids, g.finish_reason) for g in plain]
    end = turn_end_id(tokenizer)
    for r, p in zip(rows, prompts):
        ids = p + r["token_ids"] + [end]
        with torch.no_grad():
            logp = tiny_model(input_ids=torch.tensor([ids])).logits[0].float().log_softmax(-1)
        want = [float(logp[len(p) - 1 + j, t]) for j, t in enumerate(r["token_ids"] + [end])]
        assert r["token_logps"] == pytest.approx(want, abs=1e-4) and r["forward_sum"] == pytest.approx(sum(want), abs=1e-3)
        assert r["n_tokens"] == len(r["token_ids"]) and r["score_tokens"] == len(ids)
    card = read_run_card(run)
    assert card["status"] == "complete" and card["written"] == {"greedy": 5} == card["expected"]
    assert card["settings"]["n_texts"] == 5 and card["settings"]["decoding"]["repetition_penalty"] == 1.0
    assert (run / "README.md").read_text(encoding="utf-8").count("| text_id |") == 1


def test_the_same_command_on_a_complete_run_does_nothing(inputs, greedy_exp, tiny_model, tokenizer, monkeypatch):
    run = run_greedy(greedy_exp(), limit=3, model=tiny_model, tokenizer=tokenizer)
    before = rows_of(run)
    monkeypatch.setattr(pipeline, "continue_rows", lambda *a, **k: pytest.fail("a complete run was answered again"))
    assert run_greedy(greedy_exp(), limit=3, model=tiny_model, tokenizer=tokenizer) == run and rows_of(run) == before


def test_a_stopped_run_continues_to_the_same_rows(inputs, greedy_exp, tiny_model, tokenizer, monkeypatch, tmp_path):
    full = rows_of(run_greedy(greedy_exp(tag="full"), limit=5, model=tiny_model, tokenizer=tokenizer))
    calls = {"n": 0}
    real = pipeline.continue_rows

    def stop_at_the_second_batch(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("the job was killed")
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "continue_rows", stop_at_the_second_batch)
    with pytest.raises(RuntimeError, match="killed"):
        run_greedy(greedy_exp(tag="cut"), limit=5, model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "continue_rows", real)
    resumed = rows_of(run_greedy(greedy_exp(tag="cut"), limit=5, model=tiny_model, tokenizer=tokenizer))
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("token_logps", "forward_sum", "forward_mean")} for r in rows]
    assert strip(resumed) == strip(full)
    assert [r["forward_sum"] for r in resumed] == pytest.approx([r["forward_sum"] for r in full], abs=1e-4)


def test_shards_hold_every_text_once(inputs, greedy_exp, tiny_model, tokenizer):
    one = rows_of(run_greedy(greedy_exp(tag="one"), limit=5, model=tiny_model, tokenizer=tokenizer))
    shards = [rows_of(run_greedy(greedy_exp(tag="sh"), limit=5, shard=(k, 2), model=tiny_model, tokenizer=tokenizer))
              for k in (1, 2)]
    assert sorted(r["text_id"] for s in shards for r in s) == sorted(r["text_id"] for r in one)
    assert [r["text_id"] for r in shards[0]] == [r["text_id"] for r in one][0::2]


def test_a_folder_with_other_settings_is_refused(inputs, greedy_exp, tiny_model, tokenizer, monkeypatch):
    real = pipeline.continue_rows
    monkeypatch.setattr(pipeline, "continue_rows", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError):
        run_greedy(greedy_exp(), limit=3, model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "continue_rows", real)
    with pytest.raises(RunConfigError, match="different settings"):
        run_greedy(greedy_exp(max_new_tokens=6), limit=3, model=tiny_model, tokenizer=tokenizer)


@pytest.mark.parametrize("change,match", [({"batch_size": 0}, "at least 1"), ({"step": "answer"}, "greedy"),
                                          ({"tag": " "}, "non-empty"), ({"model": "no-such-model"}, "unknown model"),
                                          ({"extra": 1}, "unknown keys")])
def test_a_bad_experiment_file_is_refused(inputs, greedy_exp, change, match):
    with pytest.raises(ConfigError, match=match):
        run_greedy(greedy_exp(**change), limit=3)


def test_a_missing_key_is_refused(inputs, exp_file):
    f = exp_file("greedy_m.yaml", {k: v for k, v in SETTINGS.items() if k != "max_new_tokens"})
    with pytest.raises(ConfigError, match="missing keys"):
        run_greedy(f, limit=3)


def test_no_answer_reaches_the_step(inputs, greedy_exp, tiny_model, tokenizer, monkeypatch):
    """The texts the step asks hold the question and its qids only: the gold answers never reach the model."""
    seen = []
    real = pipeline.text_prompt
    monkeypatch.setattr(pipeline, "text_prompt", lambda tok, t, p: seen.append(t) or real(tok, t, p))
    run_greedy(greedy_exp(), limit=3, model=tiny_model, tokenizer=tokenizer)
    assert all(set(t) == {"text_id", "question", "relation", "qids"} for t in seen)
    assert [t["text_id"] for t in seen] == [t["text_id"] for t in answer_run.run_texts(3, None)]


@pytest.mark.parametrize("prompt", ["open_question_elm.json", "open_question_mallen.json", "open_question_combined.json"])
def test_a_run_asks_the_prompt_its_experiment_file_names(inputs, greedy_exp, tiny_model, tokenizer, prompt):
    """The prompt test of 2026-12-09: each prompt file runs, is recorded with its sha256, and each text is asked in it
    (a few-shot prompt with the text's own id and relation)."""
    from popqa.common.prompt import prompt_sha256, text_prompt
    run = run_greedy(greedy_exp(prompt=prompt, tag=prompt.split(".")[0]), limit=3, model=tiny_model, tokenizer=tokenizer)
    s = read_run_card(run)["settings"]
    assert (s["prompt_file"], s["prompt_sha256"]) == (prompt, prompt_sha256(prompt))
    texts = answer_run.run_texts(3, None)
    rows = continue_rows(tiny_model, tokenizer, [token_ids(tokenizer, text_prompt(tokenizer, t, prompt)) for t in texts], 5, 1)
    assert [r["token_ids"] for r in rows_of(run)] == [g.token_ids for g in rows]


def test_an_unknown_prompt_file_is_refused(inputs, greedy_exp):
    with pytest.raises(ConfigError, match="prompt"):
        run_greedy(greedy_exp(prompt="open_question_nope.json"), limit=3)


def test_a_model_named_on_the_command_line_names_the_run_and_is_recorded(inputs, greedy_exp, tiny_model, tokenizer):
    """--model (the user, 2026-12-17: six more models from the same file): the run folder and settings carry that model,
    the card records the override; the same file without it is today's run, with no override recorded."""
    run = run_greedy(greedy_exp(), limit=3, model_key="qwen3-14b", scope="all", model=tiny_model, tokenizer=tokenizer)
    card = read_run_card(run)
    assert run.name.endswith("_qwen3-14b_g-smoke3") and card["settings"]["model"] == "qwen3-14b"
    assert card["model_override"] == {"file": "qwen3-32b", "command_line": "qwen3-14b"}
    plain = read_run_card(run_greedy(greedy_exp(), limit=3, model=tiny_model, tokenizer=tokenizer))
    assert plain["run_id"].endswith("_qwen3-32b_g-smoke3") and plain["settings"]["model"] == "qwen3-32b"
    assert "model_override" not in plain
    with pytest.raises(ConfigError, match="unknown model"):
        run_greedy(greedy_exp(), limit=3, model_key="gpt", scope="all", model=tiny_model, tokenizer=tokenizer)


def test_the_script_passes_the_model_on(monkeypatch):
    from pathlib import Path
    import importlib.util
    f = Path(__file__).resolve().parents[2] / "scripts" / "greedy" / "run.py"
    spec = importlib.util.spec_from_file_location("greedy_run_script", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}
    monkeypatch.setattr(mod, "run_greedy", lambda exp, **kw: seen.update(exp=exp, **kw))
    mod.main(["--exp", "greedy_all.yaml", "--model", "llama-3.1-8b", "--scope", "popqa", "--shard=2/6"])
    assert seen["model_key"] == "llama-3.1-8b" and seen["shard"] == (2, 6)
    mod.main(["--exp", "greedy_all.yaml"])
    assert seen["model_key"] is None


def test_the_popqa_scope_is_asked_and_recorded_and_another_model_must_name_its_scope(inputs, greedy_exp, tiny_model, tokenizer):
    """--scope popqa: PopQA's own texts only (answer_run.run_texts), recorded in the settings; the old default records no
    scope; --model without --scope is refused, so a new model never runs the four files by default."""
    run = run_greedy(greedy_exp(), limit=3, model_key="qwen3-14b", scope="popqa", model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["settings"]["scope"] == "popqa"
    assert [r["text_id"] for r in rows_of(run)] == [t["text_id"] for t in answer_run.run_texts(3, None, "popqa")]
    assert "scope" not in read_run_card(run_greedy(greedy_exp(), limit=3, model=tiny_model, tokenizer=tokenizer))["settings"]
    with pytest.raises(ConfigError, match="--scope"):
        run_greedy(greedy_exp(tag="g2"), limit=3, model_key="qwen3-14b", model=tiny_model, tokenizer=tokenizer)


def test_the_script_passes_the_scope_on(monkeypatch):
    from pathlib import Path
    import importlib.util
    f = Path(__file__).resolve().parents[2] / "scripts" / "greedy" / "run.py"
    spec = importlib.util.spec_from_file_location("greedy_run_script_scope", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}
    monkeypatch.setattr(mod, "run_greedy", lambda exp, **kw: seen.update(exp=exp, **kw))
    mod.main(["--exp", "greedy_all.yaml", "--model", "qwen3-14b", "--scope", "popqa", "--shard=1/2"])
    assert seen["scope"] == "popqa"
    mod.main(["--exp", "greedy_all.yaml"])
    assert seen["scope"] is None

"""The two backends of the old filter path (elm.stages.filter.old.backends)."""

import json
import tempfile
from pathlib import Path

import pytest

from elm.common.config import prepared_dir
from elm.stages.filter.old import backends
from elm.stages.filter.results import MC_FILE, OPEN_FILE, cache_dir


def test_local_backend_runs_the_filter_end_to_end(tiny_model, tokenizer):
    pytest.importorskip("torch")
    from elm.stages.filter.old.runner import run_filter
    from elm.stages.filter.old.report import summarize_old

    if not (prepared_dir() / "papers_9108.csv").exists():
        pytest.skip("data/prepared is empty: run scripts/prepare/build_questions.py first")

    backend = backends.LocalBackend(tiny_model, tokenizer, hf_id="tiny/random", max_new_tokens=4)
    assert backend.model_id == "tiny/random" and backend.settings()["backend"] == "local"

    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_step1_") as d:
        run_filter(backend, d, limit=2, modes=["random_field", "same_field_swap"])
        mc = [json.loads(x) for x in (Path(d) / MC_FILE).read_text(encoding="utf-8").splitlines()]
        op = [json.loads(x) for x in (Path(d) / OPEN_FILE).read_text(encoding="utf-8").splitlines()]

        assert len(mc) == 2 * 2 * 2 and len(op) == 2      # papers x modes x shuffles
        for r in mc:
            assert set(r["probs"]) == {"A", "B", "C", "D"}
            assert r["chosen"] == max(r["probs"], key=r["probs"].get)
            assert r["prob_correct"] == r["probs"][r["correct_label"]]
            assert r["correct"] == int(r["chosen"] == r["correct_label"])
            assert r["answer_text"] is None
        for r in op:
            assert isinstance(r["generated_text"], str)
            assert r["m"] + r["u"] >= 1                    # every true author is matched or missed

        df, table = summarize_old(d, verbose=False)
        assert len(df) == 2 and table.loc["all", "n"] == 2


def test_openrouter_backend_uses_the_filter_cache(monkeypatch):
    seen = []

    def fake_chat(model, messages, max_tokens, timeout, cache_dir):
        seen.append((model, max_tokens, cache_dir))
        return {"text": "B", "letter_logprobs": {"B": -0.1, " A": -3.0}, "provider": "Host", "cache_key": "k"}

    b = backends.OpenRouterBackend("qwen/qwen3-32b")
    monkeypatch.setattr(b._api, "chat", fake_chat)
    r = b.mc("Question?\nAnswer:")
    assert r["chosen"] == "B" and r["probs"]["B"] > r["probs"]["A"] and r["cache_key"] == "k"
    assert b.open("T", 2000) == {"text": "B", "provider": "Host", "cache_key": "k"}
    assert seen == [("qwen/qwen3-32b", 5, cache_dir()), ("qwen/qwen3-32b", 96, cache_dir())]
    assert b.settings()["decoding"]["open_max_tokens"] == 96


def test_check_model_ids_stops_on_a_typo(monkeypatch, capsys):
    from elm.llm import openrouter
    monkeypatch.setattr(openrouter, "list_models", lambda: ["qwen/qwen3-8b", "qwen/qwen3-32b"])
    backends.check_model_ids(["qwen/qwen3-32b"])
    with pytest.raises(SystemExit, match="unknown model id"):
        backends.check_model_ids(["qwen/qwen3-33b"])
    assert "similar ids on OpenRouter" in capsys.readouterr().out

"""The OpenRouter client, tested with a FAKE ``requests.post``.

No network and no real key: nothing here can cost money. We check the
request we would send (body, headers), the parsing, the disk cache, the
retry rules and the key lookup. The cache folder is a temporary folder inside
tests/ (the filter stage passes data/cache/filter/).
"""

import tempfile
from pathlib import Path

import pytest

from elm.llm import openrouter

FAKE_KEY = "sk-test-not-a-real-key"
MESSAGES = [{"role": "user", "content": "Question?\nAnswer:"}]


class FakeResponse:
    def __init__(self, status: int, payload: dict):
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def ok(text="B", logprobs=True):
    choice = {"message": {"role": "assistant", "content": text}}
    if logprobs:
        choice["logprobs"] = {"content": [{
            "token": "B", "logprob": -0.1,
            "top_logprobs": [{"token": "B", "logprob": -0.1}, {"token": " A", "logprob": -3.0}],
        }]}
    return FakeResponse(200, {"choices": [choice]})


@pytest.fixture()
def api(monkeypatch):
    """openrouter with a fake key, a temporary cache folder inside tests/ (``api.cache``),
    no sleeping, and a fake requests.post that replays ``api.responses``."""
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_or_") as d:
        monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
        monkeypatch.setattr(openrouter.time, "sleep", lambda s: None)

        class Api:
            calls: list = []
            responses: list = []
            cache = Path(d)

        def fake_post(url, headers=None, json=None, timeout=None):
            Api.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            r = Api.responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        Api.calls, Api.responses = [], []
        monkeypatch.setattr(openrouter.requests, "post", fake_post)
        yield Api


def test_chat_request_and_parsing(api):
    api.responses = [ok()]
    r = openrouter.chat("qwen/qwen3-8b", MESSAGES, max_tokens=5, cache_dir=api.cache)

    call = api.calls[0]
    assert call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert call["headers"]["HTTP-Referer"] == "https://github.com/hanafengmeow/Enhancing_LLM_Memory"
    assert call["headers"]["X-Title"] == "Enhancing LLM Memory"
    assert call["json"] == {
        "model": "qwen/qwen3-8b", "messages": MESSAGES, "temperature": 0.0, "max_tokens": 5,
        "logprobs": True, "top_logprobs": 5, "reasoning": {"enabled": False},
    }
    assert call["timeout"] == 60

    assert r["text"] == "B"
    assert r["letter_logprobs"] == {"B": -0.1, " A": -3.0}
    assert r["raw"]["choices"][0]["message"]["content"] == "B"


def test_no_logprobs_gives_none(api):
    api.responses = [ok(logprobs=False)]
    assert openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)["letter_logprobs"] is None


def test_reasoning_switch_can_be_left_out(api):
    api.responses = [ok()]
    openrouter.chat("m", MESSAGES, max_tokens=5, reasoning_off=False, logprobs=False, cache_dir=api.cache)
    body = api.calls[0]["json"]
    assert "reasoning" not in body and "top_logprobs" not in body and body["logprobs"] is False


def test_cache_makes_the_second_call_free(api):
    api.responses = [ok(), ok("C")]
    a = openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)
    b = openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)        # same request -> from disk
    assert len(api.calls) == 1 and a["text"] == b["text"] == "B"
    c = openrouter.chat("m", MESSAGES, max_tokens=96, cache_dir=api.cache)       # different request -> new call
    assert len(api.calls) == 2 and c["text"] == "C"


def test_the_key_is_never_written_to_the_cache(api):
    api.responses = [ok()]
    openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)
    files = list(api.cache.glob("*.json"))
    assert len(files) == 1
    assert FAKE_KEY not in files[0].read_text(encoding="utf-8")


def test_retry_on_429_then_success(api):
    api.responses = [FakeResponse(429, {"error": "rate limited"}), ok()]
    assert openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)["text"] == "B"
    assert len(api.calls) == 2


def test_retry_on_timeout_then_success(api):
    api.responses = [openrouter.requests.Timeout("slow"), ok()]
    assert openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)["text"] == "B"
    assert len(api.calls) == 2


def test_gives_up_after_five_tries(api):
    api.responses = [FakeResponse(503, {"error": "down"})] * 5
    with pytest.raises(RuntimeError, match="after 5 tries"):
        openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)
    assert len(api.calls) == 5
    assert not list(api.cache.glob("*.json"))   # failures are not cached


def test_wrong_key_fails_at_once(api):
    api.responses = [FakeResponse(401, {"error": "invalid key"})]
    with pytest.raises(RuntimeError, match="401") as e:
        openrouter.chat("m", MESSAGES, max_tokens=5, cache_dir=api.cache)
    assert len(api.calls) == 1                               # no retry
    assert FAKE_KEY not in str(e.value)                      # the key is not in the error


def test_get_key_missing_and_from_dotenv(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_or_") as d:
        monkeypatch.setattr(openrouter, "ROOT", Path(d))     # never read the real .env
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")        # so teardown restores the env
        monkeypatch.delenv("OPENROUTER_API_KEY")
        with pytest.raises(RuntimeError, match=r"\.env"):
            openrouter.get_key()
        (Path(d) / ".env").write_text("OPENROUTER_API_KEY=from-dotenv\n", encoding="utf-8")
        assert openrouter.get_key() == "from-dotenv"


def test_run_many_returns_every_job_and_reports_errors():
    def boom():
        raise ValueError("bad job")

    jobs = [lambda: 10, boom, lambda: 30]
    got = dict(openrouter.run_many(jobs, n_workers=3))
    assert got[0] == 10 and got[2] == 30
    assert isinstance(got[1], ValueError)


def test_without_a_cache_folder_nothing_is_written(api):
    api.responses = [ok(), ok("C")]
    a = openrouter.chat("m", MESSAGES, max_tokens=5)
    b = openrouter.chat("m", MESSAGES, max_tokens=5)        # no cache: asked again
    assert len(api.calls) == 2 and (a["text"], b["text"]) == ("B", "C")
    assert a["cache_key"] == b["cache_key"] and not list(api.cache.glob("*"))

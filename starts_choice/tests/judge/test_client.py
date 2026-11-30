"""The OpenRouter call without a network: where the key comes from, the request it builds, what it returns, which
errors it tries again."""

import io
import json
import urllib.error

import pytest

from starts_choice.judge import client


def test_the_key_comes_from_the_environment_or_a_named_env_file(monkeypatch, tmp_path):
    monkeypatch.setenv(client.KEY_ENV, "from-env")
    assert client.get_key() == "from-env"
    monkeypatch.delenv(client.KEY_ENV)
    env = tmp_path / "my.env"
    env.write_text("OTHER=1\nOPENROUTER_API_KEY=from-file\n")
    monkeypatch.setenv(client.ENV_FILE_ENV, str(env))
    assert client.get_key() == "from-file"
    monkeypatch.setenv(client.ENV_FILE_ENV, str(tmp_path / "missing.env"))
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        client.get_key()


def test_the_request_binds_the_answer_to_the_schema():
    body = client.request_body("anthropic/claude-haiku-5.5", "the prompt", {"type": "object"}, 600, "low")
    assert body["model"] == "anthropic/claude-haiku-5.5" and body["messages"] == [{"role": "user", "content": "the prompt"}]
    assert body["max_tokens"] == 600 and body["reasoning"] == {"effort": "low"} and body["usage"] == {"include": True}
    assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "verdicts", "strict": True, "schema": {"type": "object"}}}


class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _service(monkeypatch, replies):
    """urlopen replaced: each call takes the next of ``replies`` (a dict to return, or an exception to raise)."""
    seen = []

    def urlopen(request, timeout=None):
        seen.append(request)
        nxt = replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return _Reply(json.dumps(nxt).encode())
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    monkeypatch.setenv(client.KEY_ENV, "secret-key")
    return seen


def _http(code, text="busy"):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(text.encode()))


GOOD = {"id": "gen-1", "model": "anthropic/claude-haiku-5.5", "usage": {"prompt_tokens": 9, "cost": 0.0001},
        "choices": [{"message": {"content": '{"verdicts": []}'}, "finish_reason": "stop"}]}


def test_a_completion_and_its_retries(monkeypatch):
    seen = _service(monkeypatch, [_http(429), urllib.error.URLError("down"), {"error": {"message": "overloaded"}}, GOOD])
    got = client.chat({"model": "m"}, tries=5)
    assert got == {"text": '{"verdicts": []}', "finish_reason": "stop", "model": "anthropic/claude-haiku-5.5", "id": "gen-1",
                   "usage": {"prompt_tokens": 9, "cost": 0.0001}}
    assert len(seen) == 4 and seen[0].get_header("Authorization") == "Bearer secret-key"
    assert json.loads(seen[0].data) == {"model": "m"}


def test_an_error_that_is_not_retried_and_one_that_stays(monkeypatch):
    _service(monkeypatch, [_http(401, "bad key")])
    with pytest.raises(client.JudgeCallError, match="HTTP 401: bad key") as e:
        client.chat({"model": "m"})
    assert "secret-key" not in str(e.value)
    seen = _service(monkeypatch, [_http(503)] * 3)
    with pytest.raises(client.JudgeCallError, match="3 tries: HTTP 503"):
        client.chat({"model": "m"}, tries=3)
    assert len(seen) == 3

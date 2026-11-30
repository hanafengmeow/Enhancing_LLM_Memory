"""The OpenRouter calls without a network: where the key comes from, the requests they build, what they return, which
errors are tried again and which never, and that no error text carries the key."""

import io
import json
import urllib.error

import pytest

from starts_choice.judge import client
from starts_choice.judge.client import Net

NET = Net(timeout=5.0, tries=5, pause=1.0)
GOOD = {"id": "gen-1", "model": "anthropic/claude-sonnet-5.5", "usage": {"prompt_tokens": 9, "cost": 0.0001},
        "choices": [{"message": {"content": '{"codes": "0N", "names": []}'}, "finish_reason": "stop"}]}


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
    body = client.request_body("the prompt", {"type": "object"}, 600, "low")
    assert "model" not in body and body["messages"] == [{"role": "user", "content": "the prompt"}]      # a batch names the model once
    assert body["max_tokens"] == 600 and body["reasoning"] == {"effort": "low"} and body["usage"] == {"include": True}
    assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "verdicts", "strict": True, "schema": {"type": "object"}}}
    assert client.request_body("p", {}, 1, "low", model="m")["model"] == "m"


class _Reply(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _service(monkeypatch, replies):
    """urlopen replaced: each call takes the next of ``replies`` (a dict or text to return, or an exception to raise);
    the pauses are recorded, not slept."""
    seen, pauses = [], []

    def urlopen(request, timeout=None):
        seen.append(request)
        nxt = replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return _Reply((nxt if isinstance(nxt, str) else json.dumps(nxt)).encode())
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(client.time, "sleep", pauses.append)
    monkeypatch.setenv(client.KEY_ENV, "secret-key-123")
    return seen, pauses


def _http(code, text="busy"):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(text.encode()))


def test_exactly_these_statuses_are_tried_again():
    """A 4xx that says the request or the account is wrong (400, 401, 402, 403, 404) is never tried again: a retry
    would only cost time, or money."""
    assert client.RETRY_STATUS == (408, 409, 429, 500, 502, 503, 504, 529)


def test_a_completion_and_what_is_tried_again(monkeypatch):
    seen, pauses = _service(monkeypatch, [_http(429), urllib.error.URLError("down"), {"error": {"message": "overloaded"}},
                                          "<html>gateway</html>", GOOD])
    got = client.chat({"model": "m"}, NET)
    assert got == {"text": '{"codes": "0N", "names": []}', "finish_reason": "stop", "model": "anthropic/claude-sonnet-5.5",
                   "id": "gen-1", "usage": {"prompt_tokens": 9, "cost": 0.0001}}
    assert len(seen) == 5 and pauses == [1.0, 2.0, 4.0, 8.0]                 # a 200 without a choice, and one that is no JSON, too
    assert seen[0].get_header("Authorization") == "Bearer secret-key-123" and seen[0].full_url.endswith("/chat/completions")
    assert json.loads(seen[0].data) == {"model": "m"} and seen[0].get_method() == "POST"


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404, 422])
def test_a_client_error_is_never_tried_again(monkeypatch, code):
    seen, pauses = _service(monkeypatch, [_http(code, "no credit"), GOOD])
    with pytest.raises(client.JudgeCallError, match=f"HTTP {code}: no credit"):
        client.chat({"model": "m"}, NET)
    assert len(seen) == 1 and pauses == []


@pytest.mark.parametrize("code", [408, 409, 429, 500, 502, 503, 504, 529])
def test_a_server_error_is_tried_again_up_to_the_tries(monkeypatch, code):
    seen, _ = _service(monkeypatch, [_http(code)] * 3)
    with pytest.raises(client.JudgeCallError, match=f"3 tries: HTTP {code}"):
        client.chat({"model": "m"}, Net(5.0, 3, 1.0))
    assert len(seen) == 3


def test_no_error_text_carries_the_key_or_the_request(monkeypatch):
    for replies in ([_http(401, "bad key")], [urllib.error.URLError("refused")] * 5, [_http(503)] * 5,
                    [{"choices": []}] * 5, ["not json"] * 5):
        _service(monkeypatch, list(replies))
        with pytest.raises(client.JudgeCallError) as e:
            client.chat({"model": "m", "messages": [{"role": "user", "content": "the-prompt-text"}]}, NET)
        assert "secret-key-123" not in str(e.value) and "Bearer" not in str(e.value) and "the-prompt-text" not in str(e.value)


def test_a_batch_is_submitted_once_with_its_fields_in_the_service_s_order(monkeypatch):
    seen, _ = _service(monkeypatch, [{"id": "batch-1", "status": "validating", "request_counts": {"total": 2}}])
    out = client.submit_batch("anthropic/claude-sonnet-5.5", [{"custom_id": "p1", "body": {"x": 1}}, {"custom_id": "p2", "body": {"x": 2}}], NET)
    assert out["id"] == "batch-1" and seen[0].full_url.endswith("/batches") and seen[0].get_method() == "POST"
    sent = json.loads(seen[0].data)
    assert list(sent) == ["endpoint", "model", "completion_window", "requests"]          # requests last, as the service asks
    assert sent["endpoint"] == "/v1/chat/completions" and sent["model"] == "anthropic/claude-sonnet-5.5" and len(sent["requests"]) == 2
    seen, pauses = _service(monkeypatch, [urllib.error.URLError("reset"), {"id": "batch-2"}])
    with pytest.raises(client.JudgeCallError, match="not tried again: the service may have taken the request"):
        client.submit_batch("m", [], NET)                                               # a second submit could pay twice
    assert len(seen) == 1 and pauses == []
    seen, _ = _service(monkeypatch, [_http(503), {"id": "batch-3"}])                    # a refusal by the service is safe to repeat
    assert client.submit_batch("m", [], NET)["id"] == "batch-3" and len(seen) == 2
    _service(monkeypatch, [{"object": "batch"}] * 5)
    with pytest.raises(client.JudgeCallError, match="no batch id"):
        client.submit_batch("m", [], NET)


def test_a_batch_s_state_and_its_results_over_pages(monkeypatch):
    seen, _ = _service(monkeypatch, [_http(404, "Batch job not found."), {"id": "b", "status": "in_progress"}])
    assert client.get_batch("b", NET) is None                                           # not known yet, right after the submit
    assert client.get_batch("b", NET) == {"id": "b", "status": "in_progress"} and seen[1].get_method() == "GET"
    seen, _ = _service(monkeypatch, [{"data": [{"custom_id": "p1"}], "has_more": True, "next_cursor": "c1"},
                                     {"data": [{"custom_id": "p2"}], "has_more": False, "next_cursor": None}])
    assert [e["custom_id"] for e in client.batch_results("b", NET)] == ["p1", "p2"]
    assert "limit=500" in seen[0].full_url and "cursor" not in seen[0].full_url and "cursor=c1" in seen[1].full_url
    assert client.BATCH_DONE == ("completed", "failed", "expired", "cancelled")

"""The calls the judge step makes to an outside service, OpenRouter (https://openrouter.ai/api/v1): one chat
completion at a time (``chat``), or many as an asynchronous batch at the batch price (``submit_batch``, ``get_batch``,
``batch_results``). Every completion costs money (experiments.md: only when the user asked for that run).

The API key is read from the environment (``OPENROUTER_API_KEY``), else from a ``.env`` file: the file named by
``$ELM_ENV_FILE``, else ``.env`` at the repository's root. The key is never printed, logged or written to a run: an
error's text is built from the HTTP status and the service's body only, never from the request or its headers.

What is tried again (``Net``: the tries and the pause, from the experiment file): a status of RETRY_STATUS; a network
error; an answer with status 200 that is no JSON or holds no choice. A 4xx such as 400, 401 or 402 is never tried
again. A batch's submit is tried again only on SUBMIT_RETRY_STATUS (408, 429: the service says it did not take the
request): after a 5xx, a network error or a 200 without an id the batch may exist, and a second submit would pay for
it twice (code review, 2026-11-30); ``JudgeCallError.taken`` then says whether the request was certainly not taken.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

API = "https://openrouter.ai/api/v1"
CHAT_ENDPOINT = "/v1/chat/completions"                       # the endpoint a batch's requests are for
KEY_ENV, ENV_FILE_ENV = "OPENROUTER_API_KEY", "ELM_ENV_FILE"
RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504, 529)
SUBMIT_RETRY_STATUS = (408, 429)                             # the only statuses after which a batch's submit is sent again
BATCH_DONE = ("completed", "failed", "expired", "cancelled")  # the statuses after which a batch changes no more
ROOT = Path(__file__).resolve().parents[4]                  # the repository's root


class JudgeCallError(RuntimeError):
    """A call that did not give an answer: an HTTP error that is not retried, or one that stayed after every try.
    ``taken``: False when the service certainly did not take the request (it refused with a 4xx); None when it may
    have (a 5xx, a network error, an answer that could not be read)."""

    def __init__(self, text: str, taken: bool | None = None):
        super().__init__(text)
        self.taken = taken


@dataclass(frozen=True)
class Net:
    """How a call is made: the seconds one request may take, how often it is tried, the pause before the second try
    (doubling after each). From the experiment file; recorded in run.json."""
    timeout: float
    tries: int
    pause: float


def get_key() -> str:
    """The OpenRouter key (module docstring); RuntimeError when there is none."""
    key = os.environ.get(KEY_ENV)
    if not key:
        from dotenv import dotenv_values
        file = Path(os.environ.get(ENV_FILE_ENV) or ROOT / ".env")
        key = dotenv_values(file).get(KEY_ENV) if file.is_file() else None
    if not key:
        raise RuntimeError(f"{KEY_ENV} is not set, and no .env file gives it (${ENV_FILE_ENV}, or .env at the repository's root)")
    return key


def _send(method: str, url: str, body: dict | None, net: Net, usable=lambda out: None, retry=RETRY_STATUS,
          retry_unsure: bool = True) -> dict:
    """One request, JSON in and out. ``usable(out)`` names what is wrong with a 200 answer (None: nothing). A status of
    ``retry`` is tried again; a network error and an unusable 200 answer only with ``retry_unsure`` (after them the
    service may have taken the request). Raises JudgeCallError (module docstring)."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Authorization": f"Bearer {get_key()}", "Content-Type": "application/json"}
    last = "no try"
    for attempt in range(net.tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=net.timeout) as r:
                text = r.read().decode("utf-8", "replace")
            try:
                out = json.loads(text)
            except json.JSONDecodeError:
                out, last = None, f"an answer that is no JSON: {text[:200]!r}"
            if out is not None:
                wrong = usable(out)
                if wrong is None:
                    return out
                last = wrong
            if not retry_unsure:
                raise JudgeCallError(f"{last} (not tried again: the service may have taken the request)")
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
            if e.code not in retry:
                refused = 400 <= e.code < 500                # the service says no: it holds nothing of this request
                raise JudgeCallError(last if refused or retry_unsure else
                                     f"{last} (not tried again: the service may have taken the request)",
                                     taken=False if refused else None) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"network: {type(e).__name__}: {getattr(e, 'reason', e)}"[:300]
            if not retry_unsure:
                raise JudgeCallError(f"{last} (not tried again: the service may have taken the request)") from None
        if attempt + 1 < net.tries:
            time.sleep(net.pause * 2 ** attempt)
    raise JudgeCallError(f"{net.tries} tries: {last}", taken=False if last.startswith("HTTP 4") else None)


def request_body(prompt: str, schema: dict, max_tokens: int, reasoning_effort: str, model: str | None = None) -> dict:
    """The request of one completion: one user message, the answer bound to ``schema`` (strict), the reasoning effort,
    and the usage with its cost asked back. ``model``: named for a single call; a batch names it once for all."""
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "reasoning": {"effort": reasoning_effort},
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdicts", "strict": True, "schema": schema}},
            "usage": {"include": True}}
    return body if model is None else {"model": model, **body}


def completion(out: dict) -> dict:
    """What the step keeps of a chat completion: ``{"text", "finish_reason", "model", "id", "usage"}`` (the model and
    the usage as the service reports them)."""
    choice = out["choices"][0]
    return {"text": (choice.get("message") or {}).get("content") or "", "finish_reason": choice.get("finish_reason"),
            "model": out.get("model"), "id": out.get("id"), "usage": out.get("usage") or {}}


def _no_choice(out: dict) -> str | None:
    return None if isinstance(out, dict) and out.get("choices") else f"no choice in the answer: {json.dumps(out)[:300]}"


def chat(body: dict, net: Net) -> dict:
    """One completion now (``completion``)."""
    return completion(_send("POST", f"{API}/chat/completions", body, net, usable=_no_choice))


def submit_batch(model: str, requests: list[dict], net: Net) -> dict:
    """Submit ``requests`` ([{"custom_id", "body"}], the bodies without a model) as one batch of chat completions of
    ``model``; returns the service's batch object (``id``, ``status``, ...). The fields before ``requests`` in the
    body, as the service asks. Sent again only after a 408 or 429 (SUBMIT_RETRY_STATUS); any other failure raises at
    once, with ``taken`` False when the service refused it (a 4xx) and None when the batch may exist."""
    body = {"endpoint": CHAT_ENDPOINT, "model": model, "completion_window": "24h", "requests": requests}
    return _send("POST", f"{API}/batches", body, net, retry=SUBMIT_RETRY_STATUS, retry_unsure=False,
                 usable=lambda o: None if isinstance(o, dict) and o.get("id") else f"no batch id in the answer: {json.dumps(o)[:300]}")


def get_batch(batch_id: str, net: Net) -> dict | None:
    """The batch object (``status``, ``request_counts``, ``usage``), or None while the service does not know the id yet
    (a 404 right after the submit)."""
    try:
        return _send("GET", f"{API}/batches/{urllib.parse.quote(batch_id)}", None, net)
    except JudgeCallError as e:
        if str(e).startswith("HTTP 404"):
            return None
        raise


def batch_results(batch_id: str, net: Net, page_size: int = 500) -> list[dict]:
    """Every result entry of a finished batch ({"custom_id", "response": {"status_code", "body"}, "error"}), all pages
    (``data``, ``has_more``, ``next_cursor``: read against the service on 2026-11-30, 20 results in pages of 7), in
    the service's order (not the requests'). The caller checks their number against the batch's own counts."""
    out, cursor = [], None
    while True:
        query = urllib.parse.urlencode({"limit": page_size, **({"cursor": cursor} if cursor else {})})
        page = _send("GET", f"{API}/batches/{urllib.parse.quote(batch_id)}/results?{query}", None, net,
                     usable=lambda o: None if isinstance(o, dict) and isinstance(o.get("data"), list) else f"no data in the results page: {json.dumps(o)[:300]}")
        out += page["data"]
        cursor = page.get("next_cursor")
        if not page.get("has_more") or not cursor:
            return out


def list_batches(net: Net, limit: int = 20) -> list[dict]:
    """The account's latest batches (``id``, ``status``, ``created_at``, ``request_counts``), newest first: what to look
    at when a submission was written but its id never came back."""
    page = _send("GET", f"{API}/batches?{urllib.parse.urlencode({'limit': limit})}", None, net,
                 usable=lambda o: None if isinstance(o, dict) and isinstance(o.get("data"), list) else f"no data in the list: {json.dumps(o)[:300]}")
    return page["data"]

"""The one call the judge step makes to an outside service: a chat completion of a hosted model through OpenRouter
(https://openrouter.ai/api/v1), with a JSON schema for the answer. Every call costs money (experiments.md: only when
the user asked for that run).

The API key is read from the environment (``OPENROUTER_API_KEY``), else from a ``.env`` file: the file named by
``$ELM_ENV_FILE``, else ``.env`` at the repository's root. The key is never printed, logged or written to a run.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_ENV, ENV_FILE_ENV = "OPENROUTER_API_KEY", "ELM_ENV_FILE"
RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504, 529)
ROOT = Path(__file__).resolve().parents[4]                  # the repository's root


class JudgeCallError(RuntimeError):
    """A call that did not give an answer: an HTTP error that is not retried, or one that stayed after every try."""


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


def request_body(model: str, prompt: str, schema: dict, max_tokens: int, reasoning_effort: str) -> dict:
    """The request: one user message, the answer bound to ``schema`` (strict), the reasoning effort, and the usage with
    its cost asked back."""
    return {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "reasoning": {"effort": reasoning_effort},
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdicts", "strict": True, "schema": schema}},
            "usage": {"include": True}}


def chat(body: dict, timeout: float = 180.0, tries: int = 5, pause: float = 2.0) -> dict:
    """One completion: ``{"text", "finish_reason", "model", "id", "usage"}`` (the model and the usage as the service
    reports them). A status of RETRY_STATUS or a network error is tried again up to ``tries`` times, the pause doubling;
    any other error, and one that stays, raises JudgeCallError with the status and the service's message."""
    data = json.dumps(body).encode("utf-8")
    headers = {"Authorization": f"Bearer {get_key()}", "Content-Type": "application/json"}
    last = "no try"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(API_URL, data=data, headers=headers), timeout=timeout) as r:
                out = json.loads(r.read().decode("utf-8"))
            if "choices" not in out:                         # the service answers 200 with an error object at times
                last = f"no choices: {json.dumps(out)[:300]}"
            else:
                choice = out["choices"][0]
                return {"text": choice["message"].get("content") or "", "finish_reason": choice.get("finish_reason"),
                        "model": out.get("model"), "id": out.get("id"), "usage": out.get("usage") or {}}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
            if e.code not in RETRY_STATUS:
                raise JudgeCallError(last) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"network: {e!r}"[:300]
        if attempt + 1 < tries:
            time.sleep(pause * 2 ** attempt)
    raise JudgeCallError(f"{tries} tries: {last}")

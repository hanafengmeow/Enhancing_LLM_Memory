"""Call hosted models through OpenRouter (no GPU needed).

Used by the OpenRouter backend of the filter stage so it can run from a laptop.
The API key is read from the environment or from ``PROJECT/.env``
(``OPENROUTER_API_KEY=...``). The key is never printed and never stored in a
result file.

With a ``cache_dir``, every successful response is cached on disk
(``<cache_dir>/<sha256>.json``; the filter stage uses data/cache/filter/), so
running the same request twice is free and a stopped run can continue.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, Iterator

import requests
from tqdm import tqdm

from ..common.config import ROOT
from ..common.files import write_json_atomic

API_BASE = "https://openrouter.ai/api/v1"
# OpenRouter asks apps to identify themselves with these two headers.
APP_HEADERS = {
    "HTTP-Referer": "https://github.com/hanafengmeow/Enhancing_LLM_Memory",
    "X-Title": "Enhancing LLM Memory",
}
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


# ── key ──────────────────────────────────────────────────────────────────────

def get_key() -> str:
    """OPENROUTER_API_KEY from the environment, else from PROJECT/.env."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Create PROJECT/.env with a line "
            "'OPENROUTER_API_KEY=...' (see .env.example)."
        )
    return key


# ── cache ────────────────────────────────────────────────────────────────────

def request_body(model: str, messages: list[dict], max_tokens: int, temperature: float = 0.0,
                 logprobs: bool = True, top_logprobs: int = 5, reasoning_off: bool = True) -> dict:
    """The JSON body of one chat request (also what the cache key is made from)."""
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "logprobs": logprobs,
    }
    if logprobs:
        body["top_logprobs"] = top_logprobs
    if reasoning_off:
        body["reasoning"] = {"enabled": False}
    return body


def cache_key(model: str, body: dict) -> str:
    """Name (without .json) of the cache file that holds the raw response."""
    key = model + "\n" + json.dumps(body, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# ── HTTP ─────────────────────────────────────────────────────────────────────

def _post(body: dict, timeout: float, max_tries: int = 5) -> dict:
    """POST to /chat/completions with exponential backoff on 429/5xx/timeouts."""
    headers = {
        "Authorization": f"Bearer {get_key()}",
        "Content-Type": "application/json",
        **APP_HEADERS,
    }
    delay = 2.0
    last_error = "unknown"
    for _ in range(max_tries):
        try:
            r = requests.post(f"{API_BASE}/chat/completions", headers=headers,
                              json=body, timeout=timeout)
            if r.status_code in RETRY_STATUS:
                last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            elif r.status_code >= 400:
                # Bad request, wrong key (401), no credit (402), unknown model
                # (404): trying again will not help, so stop at once.
                raise RuntimeError(f"OpenRouter HTTP {r.status_code}: {r.text[:300]}")
            else:
                data = r.json()
                # OpenRouter can return 200 with an error object and no choices.
                if data.get("choices"):
                    return data
                last_error = f"no choices in response: {json.dumps(data)[:200]}"
        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = f"{type(e).__name__}: {e}"
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"OpenRouter request failed after {max_tries} tries: {last_error}")


def _parse(data: dict) -> dict:
    """Pull the text and the first-token logprobs out of a response."""
    choice = data["choices"][0]
    message = choice.get("message") or {}
    text = message.get("content") or ""

    letter_logprobs = None
    lp = choice.get("logprobs")
    if lp and lp.get("content"):
        first = lp["content"][0]
        letter_logprobs = {}
        for t in first.get("top_logprobs") or []:
            letter_logprobs[t["token"]] = float(t["logprob"])
        # Make sure the token that was actually generated is in the dict.
        if "token" in first and first["token"] not in letter_logprobs and "logprob" in first:
            letter_logprobs[first["token"]] = float(first["logprob"])
        if not letter_logprobs:
            letter_logprobs = None
    return {"text": text, "letter_logprobs": letter_logprobs, "raw": data,
            "provider": data.get("provider"), "usage": data.get("usage")}


def chat(model: str, messages: list[dict], max_tokens: int, temperature: float = 0.0,
         logprobs: bool = True, top_logprobs: int = 5, reasoning_off: bool = True,
         timeout: float = 60, use_cache: bool = True, cache_dir: str | Path | None = None) -> dict:
    """One chat completion.

    Returns ``{"text", "letter_logprobs", "raw", "provider", "usage",
    "cache_key"}``. ``provider`` is the company that served the request (it
    can change from request to request); ``cache_key`` names the cache file
    with the raw response (``<cache_dir>/<cache_key>.json``).
    ``letter_logprobs`` maps token -> logprob for the FIRST generated token
    (top-``top_logprobs`` alternatives), or None if the provider returned no
    logprobs. ``reasoning_off`` sends OpenRouter's unified switch
    ``{"reasoning": {"enabled": false}}``, which turns off Qwen3 thinking.
    Without ``cache_dir`` nothing is read from or written to disk.
    """
    body = request_body(model, messages, max_tokens, temperature, logprobs, top_logprobs, reasoning_off)
    key = cache_key(model, body)
    cpath = Path(cache_dir) / f"{key}.json" if cache_dir is not None else None
    if use_cache and cpath is not None and cpath.exists():
        data = json.loads(cpath.read_text(encoding="utf-8"))
    else:
        data = _post(body, timeout)
        if cpath is not None:
            write_json_atomic(cpath, data)
    out = _parse(data)
    out["cache_key"] = key
    return out


def list_models(filter_substring: str | None = None, timeout: float = 30) -> list[str]:
    """Model ids on OpenRouter (public endpoint, no key needed), optionally
    filtered by a case-insensitive substring such as ``"qwen3"``."""
    r = requests.get(f"{API_BASE}/models", headers=APP_HEADERS, timeout=timeout)
    r.raise_for_status()
    ids = [m["id"] for m in r.json().get("data", [])]
    if filter_substring:
        s = filter_substring.lower()
        ids = [i for i in ids if s in i.lower()]
    return sorted(ids)


# ── parallel helper ──────────────────────────────────────────────────────────

def run_many(jobs: Iterable[Callable[[], object]], n_workers: int = 8,
             desc: str | None = None) -> Iterator[tuple[int, object]]:
    """Run zero-argument callables in a thread pool.

    Yields ``(job_index, result)`` in completion order with a tqdm bar. If a
    job raises, the exception object is yielded in place of the result, so
    the caller can skip that item and continue.
    """
    jobs = list(jobs)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(job): i for i, job in enumerate(jobs)}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            i = futures[fut]
            try:
                yield i, fut.result()
            except Exception as e:  # noqa: BLE001 - report, do not stop the run
                yield i, e

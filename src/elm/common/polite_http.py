"""A polite HTTP session for a shared, keyless API: a minimum interval between calls, exponential backoff
on 429 / 5xx / network errors, and a stop after too many failed calls in a row. It knows nothing about
the task. ``sleep``, ``clock`` and ``http`` are injectable, so tests need neither network nor real
waiting; ``requests`` is imported only when no ``http`` is given (stdlib otherwise)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

RETRY_STATUS = {429, 500, 502, 503, 504}   # asked again after a backoff; status 0 = network error
ANSWERED_STATUS = {200, 404}               # a real answer (404: unknown id), not a refusal
DEFAULT_HEADERS = {"User-Agent": "Enhancing_LLM_Memory/0.1 (NEU capstone; keyless)", "Accept": "application/json"}


class ApiRefused(RuntimeError):
    """Too many calls in a row failed: the API is refusing us. Wait a while and run the same command again."""


@dataclass
class Reply:
    """What one call returned after its retries: the HTTP status (0 = network error) and the parsed JSON body
    (None when there was none)."""
    status: int
    data: Any


class Session:
    """At least ``interval`` seconds between calls; on 429, 5xx or a network error it waits 2, 4, 8, ... up
    to ``max_backoff`` seconds and asks again, ``max_retries`` times, then the call has FAILED (a ``Reply``
    whose status is not in ``ANSWERED_STATUS``). After ``max_fail_streak`` failed calls in a row it raises
    ``ApiRefused``. ``http`` is anything with ``request(method, url, params=, json=, timeout=, headers=)``
    returning an object with ``status_code`` and ``json()`` (default: a ``requests.Session``)."""

    def __init__(self, interval: float = 1.0, max_retries: int = 6, max_backoff: float = 64.0,
                 max_fail_streak: int = 15, timeout: float = 60.0, headers: dict | None = None,
                 sleep: Callable = time.sleep, clock: Callable = time.monotonic, http=None):
        self.interval, self.max_retries, self.max_backoff = interval, max_retries, max_backoff
        self.max_fail_streak, self.timeout, self.sleep, self.clock = max_fail_streak, timeout, sleep, clock
        self.headers = DEFAULT_HEADERS if headers is None else headers
        if http is None:
            import requests
            http = requests.Session()
        self.http = http
        self._last_call: float | None = None
        self.n_calls = self.n_retries = self.n_failed = self.fail_streak = 0

    def get(self, url: str, params: dict | None = None) -> Reply:
        return self._call("GET", url, params=params)

    def post(self, url: str, params: dict | None = None, json: dict | None = None) -> Reply:
        return self._call("POST", url, params=params, json=json)

    def _call(self, method: str, url: str, params: dict | None = None, json: dict | None = None) -> Reply:
        backoff, reply = 2.0, Reply(0, None)
        for attempt in range(self.max_retries + 1):
            reply = self._send(method, url, params, json)
            if (reply.status in RETRY_STATUS or reply.status == 0) and attempt < self.max_retries:
                self.n_retries += 1
                self.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)
                continue
            break
        if reply.status in ANSWERED_STATUS:
            self.fail_streak = 0
            return reply
        self.n_failed += 1
        self.fail_streak += 1
        if self.fail_streak >= self.max_fail_streak:
            raise ApiRefused(f"{self.fail_streak} calls in a row failed (last status {reply.status})")
        return reply

    def _send(self, method: str, url: str, params: dict | None, json: dict | None) -> Reply:
        if self._last_call is not None:
            wait = self.interval - (self.clock() - self._last_call)
            if wait > 0:
                self.sleep(wait)
        self.n_calls += 1
        try:
            r = self.http.request(method, url, params=params, json=json, timeout=self.timeout, headers=self.headers)
        except Exception as e:  # noqa: BLE001 - a network error is a failed attempt, asked again
            self._last_call = self.clock()
            return Reply(0, str(e))
        self._last_call = self.clock()
        try:
            data = r.json()
        except ValueError:
            data = None
        return Reply(r.status_code, data)

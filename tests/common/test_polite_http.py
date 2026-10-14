"""The polite keyless session (elm.common.polite_http): interval, backoff, failures, the stop after a streak.
The ``polite_session`` fixture (tests/conftest.py) gives a fake HTTP layer and a fake clock."""

import pytest

from elm.common.polite_http import ApiRefused


def refuse(method, url, params, body):
    return 429, None


def test_interval_between_calls_uses_the_clock(polite_session):
    s = polite_session(lambda *a: (200, {"ok": 1}), interval=1.5)
    assert s.get("u").data == {"ok": 1}
    s.get("u")                                                # 1.5 s after the first call returned
    assert s.clock.sleeps == [1.5] and s.n_calls == 2 and s.n_failed == 0


def test_post_passes_params_body_and_headers(polite_session):
    s = polite_session(lambda m, u, p, b: (200, {"got": b}))
    reply = s.post("u", params={"fields": "authors"}, json={"ids": ["a"]})
    assert reply.status == 200 and reply.data == {"got": {"ids": ["a"]}}
    assert s.http.calls == [("POST", "u", {"fields": "authors"}, {"ids": ["a"]})]


def test_backoff_on_429_doubles_up_to_64_without_real_sleeping(polite_session):
    n = {"calls": 0}

    def flaky(method, url, params, body):
        n["calls"] += 1
        return (429, None) if n["calls"] <= 3 else (200, {"fine": True})

    s = polite_session(flaky)
    assert s.get("u").data == {"fine": True}
    assert s.clock.sleeps == [2.0, 4.0, 8.0] and s.n_retries == 3 and s.n_failed == 0 and s.fail_streak == 0

    s = polite_session(refuse)                               # never answers: 6 retries, then the call failed
    assert s.get("u").status == 429
    assert s.clock.sleeps == [2.0, 4.0, 8.0, 16.0, 32.0, 64.0] and s.n_calls == 7 and s.n_failed == 1
    assert s.get("u").status == 429                            # the interval wait, then the backoff starts over at 2
    assert s.clock.sleeps[6:] == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0] and s.n_failed == 2


def test_network_error_and_5xx_are_retried_then_fail(polite_session):
    def boom(method, url, params, body):
        raise ConnectionError("no network")
    s = polite_session(boom, max_retries=1)
    assert s.get("u").status == 0 and s.n_calls == 2 and s.n_failed == 1
    s = polite_session(lambda *a: (503, None), max_retries=2)
    assert s.get("u").status == 503 and s.n_calls == 3 and s.n_retries == 2


def test_404_is_an_answer_and_400_a_failure_without_retry(polite_session):
    s = polite_session(lambda *a: (404, {"error": "unknown id"}))
    assert s.get("u").status == 404 and s.n_failed == 0 and s.clock.sleeps == []
    s = polite_session(lambda *a: (400, None))
    assert s.get("u").status == 400 and s.n_failed == 1 and s.n_retries == 0


def test_stops_after_max_fail_streak_and_a_success_resets_it(polite_session):
    s = polite_session(refuse, max_retries=0, max_fail_streak=3)
    s.get("u"), s.get("u")
    assert s.fail_streak == 2
    with pytest.raises(ApiRefused):
        s.get("u")
    n = {"calls": 0}

    def alternate(method, url, params, body):
        n["calls"] += 1
        return (200, {}) if n["calls"] % 2 == 0 else (429, None)

    s = polite_session(alternate, max_retries=0, max_fail_streak=2)
    for _ in range(6):
        s.get("u")                                           # fail, ok, fail, ok, ...: never two in a row
    assert s.n_failed == 3 and s.fail_streak == 0

"""What the judge tests share: the made-up papers' ids, an experiment file's values, a judge's answer in its compact
form, and the service in memory (single calls; the batch API)."""

import json
import time

import pytest

from shared_core.common.files import iter_jsonl_resume

from starts_choice.judge import pipeline

IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]
JUDGE = dict(description="test", step="judge", model="qwen3-32b", tag="j", answer_tag="t", shards=2, papers=["papers_tune.jsonl"],
             judge_model="anthropic/claude-sonnet-5.5", prompt="judge_candidates_v1.txt", reasoning_effort="low", max_tokens=500,
             mode="sync", max_attempts=3, workers=1, batch_size=4, call_tries=2, timeout_seconds=5, retry_pause_seconds=1,
             poll_seconds=0.001, unknown_looks=3)
LETTER = {"names": "N", "names_plus_text": "T", "no_names": "X", "broken": "B"}
FIRST = {"Ann Lee; Bo Park": "p1", "Max Other": "p2", "Ned Stray": "p3", "Pat Guess": "p4", "Ivy Chen; Jo Kim": "p5", "Lou Reed": "p6"}


def answer(labels, names=None):
    """A judge's answer in its compact form: "0N 1T ..." and the names of the candidates coded T."""
    return json.dumps({"codes": " ".join(f"{i}{LETTER.get(lab, lab)}" for i, lab in enumerate(labels)),
                       "names": [{"n": i, "names": v} for i, v in (names or {}).items()]})


def texts_of(body) -> list[str]:
    return [json.loads(line)["text"] for line in body["messages"][0]["content"].splitlines() if line.startswith('{"n": ')]


def by_text(texts):
    """A judge that reads the made-up candidates as a person would: an empty text is no_names, the rest are names."""
    return answer(["no_names" if not t.strip() else "names" for t in texts])


def completion(text, body, model=None):
    return {"text": text, "finish_reason": "stop", "model": model or body.get("model"), "id": "gen-x",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001}}


def sync(monkeypatch, reply, calls=None, delay=0.0):
    """client.chat replaced: ``reply(texts)`` gives the answer text for a paper's candidates (or raises); ``delay``:
    the seconds a call takes (so that a test of what is still started after a failure does not race)."""
    def chat(body, net):
        if calls is not None:
            calls.append(FIRST[texts_of(body)[0]])
        if delay:
            time.sleep(delay)
        return completion(reply(texts_of(body)), body)
    monkeypatch.setattr(pipeline.client, "chat", chat)


class FakeBatches:
    """The service's batch API in memory: ``reply(texts)`` gives each request's answer text; a batch is in_progress
    for its first ``slow`` looks (the first look does not know it yet), then done with ``status``. ``drop``: papers
    whose request gets no result once (the batch's counts say so). ``short``: how many of the first reads of results
    return one entry fewer than the batch counts (a page that was not read). ``fail``: papers whose request the service
    reports as failed once (an entry with an error, counted in ``failed``). ``extra(out)``: one more entry than the
    counts; ``swap(out)``: an entry put in the place of the last one (the number stays). ``counts(c)``: what the done
    batch reports as its request_counts instead of ``c``."""

    def __init__(self, monkeypatch, reply, slow=2, status="completed", drop=(), short=0, extra=None, fail=(), swap=None,
                 counts=lambda c: c):
        self.reply, self.slow, self.status, self.drop, self.short, self.extra = reply, slow, status, set(drop), short, extra
        self.fail, self.swap, self.counts = set(fail), swap, counts
        self.submitted, self.looks, self.fetched, self.entries = {}, {}, [], {}
        monkeypatch.setattr(pipeline.client, "submit_batch", self.submit)
        monkeypatch.setattr(pipeline.client, "get_batch", self.get)
        monkeypatch.setattr(pipeline.client, "batch_results", self.results)
        monkeypatch.setattr(pipeline.client, "chat", lambda body, net: pytest.fail("batch mode makes no single call"))

    def submit(self, model, requests, net):
        bid = f"batch-{len(self.submitted) + 1}"
        self.submitted[bid] = (model, requests)
        return {"id": bid, "status": "validating", "request_counts": {"total": len(requests), "completed": 0, "failed": 0}}

    def _finish(self, bid):
        model, requests = self.submitted[bid]
        out = []
        for r in reversed(requests):                                   # not in the requests' order
            if r["custom_id"] in self.drop:
                self.drop.discard(r["custom_id"])                      # no result for it, once
                continue
            if r["custom_id"] in self.fail:
                self.fail.discard(r["custom_id"])                      # the service says this request failed, once
                out.append({"custom_id": r["custom_id"], "error": {"code": "server_error", "message": "overloaded"}, "response": None})
                continue
            c = completion(self.reply(texts_of(r["body"])), r["body"], model)
            out.append({"custom_id": r["custom_id"], "error": None, "response": {"status_code": 200, "body": {
                "id": c["id"], "model": c["model"], "usage": c["usage"],
                "choices": [{"message": {"content": c["text"]}, "finish_reason": "stop"}]}}})
        self.entries[bid] = out if self.status == "completed" else []

    def get(self, bid, net):
        self.looks[bid] = self.looks.get(bid, 0) + 1
        if self.looks[bid] == 1:
            return None
        n = len(self.submitted[bid][1])
        if self.looks[bid] <= self.slow:
            return {"id": bid, "status": "in_progress", "usage": None, "request_counts": {"total": n, "completed": 0, "failed": 0}}
        if bid not in self.entries:
            self._finish(bid)
        failed = sum(1 for e in self.entries[bid] if e["error"])
        return {"id": bid, "status": self.status, "usage": {"cost": 0.004},
                "request_counts": self.counts({"total": n, "completed": len(self.entries[bid]) - failed, "failed": failed})}

    def results(self, bid, net):
        self.fetched.append(bid)
        out = list(self.entries[bid])
        if self.extra:
            out = out + [self.extra(out)]
        if self.swap:
            out = out[:-1] + [self.swap(out)]
        if self.short > 0:
            self.short -= 1
            return out[:-1]
        return out


def read_rows(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))



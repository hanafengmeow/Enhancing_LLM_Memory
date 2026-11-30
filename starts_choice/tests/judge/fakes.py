"""What the judge tests share: the made-up papers' ids, an experiment file's values, a judge's answer in its compact
form, and the service in memory (single calls; the batch API)."""

import json

import pytest

from shared_core.common.files import iter_jsonl_resume

from starts_choice.judge import pipeline

IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]
JUDGE = dict(description="test", step="judge", model="qwen3-32b", tag="j", answer_tag="t", shards=2, papers=["papers_tune.jsonl"],
             judge_model="anthropic/claude-sonnet-5.5", prompt="judge_candidates_v1.txt", reasoning_effort="low", max_tokens=500,
             mode="sync", max_attempts=3, workers=1, batch_size=4, call_tries=2, timeout_seconds=5, retry_pause_seconds=1,
             poll_seconds=0.001)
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


def sync(monkeypatch, reply, calls=None):
    """client.chat replaced: ``reply(texts)`` gives the answer text for a paper's candidates (or raises)."""
    def chat(body, net):
        if calls is not None:
            calls.append(FIRST[texts_of(body)[0]])
        return completion(reply(texts_of(body)), body)
    monkeypatch.setattr(pipeline.client, "chat", chat)


class FakeBatches:
    """The service's batch API in memory: ``reply(texts)`` gives each request's answer text; a batch is in_progress
    for its first ``slow`` looks (the first look does not know it yet), then completed."""

    def __init__(self, monkeypatch, reply, slow=2, status="completed", drop=()):
        self.reply, self.slow, self.status, self.drop = reply, slow, status, set(drop)
        self.submitted, self.looks, self.fetched = {}, {}, []
        monkeypatch.setattr(pipeline.client, "submit_batch", self.submit)
        monkeypatch.setattr(pipeline.client, "get_batch", self.get)
        monkeypatch.setattr(pipeline.client, "batch_results", self.results)
        monkeypatch.setattr(pipeline.client, "chat", lambda body, net: pytest.fail("batch mode makes no single call"))

    def submit(self, model, requests, net):
        bid = f"batch-{len(self.submitted) + 1}"
        self.submitted[bid] = (model, requests)
        return {"id": bid, "status": "validating", "request_counts": {"total": len(requests), "completed": 0, "failed": 0}}

    def get(self, bid, net):
        self.looks[bid] = self.looks.get(bid, 0) + 1
        if self.looks[bid] == 1:
            return None
        done = self.looks[bid] > self.slow
        return {"id": bid, "status": self.status if done else "in_progress", "usage": {"cost": 0.004} if done else None,
                "request_counts": {"total": len(self.submitted[bid][1]), "completed": len(self.submitted[bid][1]), "failed": 0}}

    def results(self, bid, net):
        self.fetched.append(bid)
        model, requests = self.submitted[bid]
        out = []
        for r in reversed(requests):                                   # not in the requests' order
            if r["custom_id"] in self.drop:
                self.drop.discard(r["custom_id"])                      # missing from the results once
                continue
            c = completion(self.reply(texts_of(r["body"])), r["body"], model)
            out.append({"custom_id": r["custom_id"], "error": None, "response": {"status_code": 200, "body": {
                "id": c["id"], "model": c["model"], "usage": c["usage"],
                "choices": [{"message": {"content": c["text"]}, "finish_reason": "stop"}]}}})
        return out


def read_rows(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))



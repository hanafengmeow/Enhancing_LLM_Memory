"""The judge step with a fake service (no network, no money): the prompt it sends, the checks on an answer, the rows
it writes, what a stop keeps, the attempts, the resume in both modes, and the experiment file's checks. The candidates
are the ``answered`` fixture's: the ordinary pool of the six made-up papers, 4 candidates a paper, in 2 shards."""

import json

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.judge import pipeline
from starts_choice.judge.client import JudgeCallError
from starts_choice.judge.pipeline import JudgeAnswerError, load_experiment, run_judge
from starts_choice.judge.results import BATCH_COLUMNS, CALL_COLUMNS, LABELS, VERDICT_COLUMNS, load_verdicts, run_readme

from fakes import IDS, JUDGE, FakeBatches, answer, by_text, read_rows, sync

@pytest.fixture
def judge_exp(tmp_path):
    def write(name="judge_j.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**JUDGE, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


def test_the_sync_run_end_to_end_with_a_fake_judge(answered, copy_root, judge_exp, monkeypatch):
    calls = []
    bodies = []
    real_body = pipeline.client.request_body
    monkeypatch.setattr(pipeline.client, "request_body", lambda *a, **k: bodies.append(real_body(*a, **k)) or bodies[-1])
    sync(monkeypatch, by_text, calls)
    run = run_judge(judge_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_j")
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "calls.jsonl.gz", "run.json", "verdicts.jsonl.gz"]
    rows, log = read_rows(run, "verdicts"), read_rows(run, "calls")
    assert [r["paper_id"] for r in rows] == IDS == calls                                     # the inputs' order, one call each
    assert all(list(r) == list(VERDICT_COLUMNS) and r["n_candidates"] == 4 and r["pool"] == "ordinary" and r["attempts"] == 1
               and r["source"] == "sync" for r in rows)
    assert all(list(r) == list(CALL_COLUMNS) and r["accepted"] and r["why"] is None and r["error"] is None for r in log) and len(log) == 6
    p4 = rows[3]                                         # its 4th stored sample is the empty text
    assert p4["labels"] == ["names", "names", "names", "no_names"] and p4["names"] == [None] * 4
    assert json.loads(p4["raw"]) == {"codes": "0N 1N 2N 3X", "names": []}
    assert all("model" not in b and b["max_tokens"] == 500 and b["reasoning"] == {"effort": "low"}
               and b["response_format"]["json_schema"]["strict"] for b in bodies)
    sent = "\n".join(b["messages"][0]["content"] for b in bodies)
    assert "Ann Lee; Bo Park" in sent and "Tree-structured" not in sent and "Di Evans" not in sent    # no title, no true author
    card = read_run_card(run)
    assert card["written"] == {"judge": 6} and card["label_counts"] == {"names": 23, "no_names": 1}
    assert card["calls"] == {"accepted": 6} and card["cost_usd"] == card["cost_sync_usd"] == pytest.approx(0.006)
    assert card["tokens"] == {"prompt_tokens": 600, "completion_tokens": 120} and card["batches"]["fetched"] == 0
    s = card["settings"]
    assert (s["judge_model"], s["mode"], s["max_attempts"], s["timeout_seconds"], s["call_tries"]) == \
        ("anthropic/claude-sonnet-5.5", "sync", 3, 5, 2) and len(card["upstream_runs"]) == 2
    assert card["inputs"][-1]["file"].endswith("judge_candidates_v1.txt")
    assert (run / "README.md").read_text() == run_readme(card) and "labels: {'names': 23, 'no_names': 1}" in run_readme(card)
    got = load_verdicts(run)
    assert list(got["verdicts"]) == IDS and set(got["verdicts"]["p1"]["labels"]) <= set(LABELS)
    monkeypatch.setattr(pipeline.client, "chat", lambda body, net: pytest.fail("a complete run calls nobody"))
    assert run_judge(judge_exp()) == run and run_judge(judge_exp(mode="batch", workers=4)) == run     # however it is asked


def test_a_refused_answer_is_kept_and_paid_and_the_paper_is_asked_at_most_max_attempts_times(answered, copy_root, judge_exp, monkeypatch):
    """Code review P2-1 and the attempts: every answer received is a row of calls.jsonl with its usage, and the run's
    cost counts it. p1's first answer does not parse: it is asked a second time, and only it."""
    calls, first = [], {"seen": False}

    def flaky(texts):
        if texts[0] == "Ann Lee; Bo Park" and not first["seen"]:
            first["seen"] = True
            return "sorry"
        return by_text(texts)
    sync(monkeypatch, flaky, calls)
    run = run_judge(judge_exp(tag="again"))
    assert calls == [*IDS, "p1"]                                                             # the round, then p1 once more
    log = read_rows(run, "calls")
    assert [(r["paper_id"], r["attempt"], r["accepted"]) for r in log] == [("p1", 1, False), *((p, 1, True) for p in IDS[1:]), ("p1", 2, True)]
    assert log[0]["raw"] == "sorry" and "no JSON" in log[0]["why"] and log[0]["usage"]["cost"] == 0.001
    card = read_run_card(run)
    assert card["calls"] == {"refused": 1, "accepted": 6} and card["cost_usd"] == pytest.approx(0.007)   # 7 answers were paid for
    assert {r["paper_id"]: r["attempts"] for r in read_rows(run, "verdicts")}["p1"] == 2
    calls.clear()
    sync(monkeypatch, lambda texts: answer(["names"] * 3) if texts[0] == "Ivy Chen; Jo Kim" else by_text(texts), calls)
    with pytest.raises(JudgeAnswerError, match="1 paper\\(s\\) have no usable answer after 3 answers each \\(the first: p5"):
        run_judge(judge_exp(tag="never"))
    assert calls.count("p5") == 3 and len(calls) == 6 + 2                                    # exactly max_attempts, the others once
    stopped = next(p for p in run.parent.iterdir() if p.name.endswith("_never"))
    assert [r["paper_id"] for r in read_rows(stopped, "verdicts")] == ["p1", "p2", "p3", "p4", "p6"]     # everything else is kept
    assert [r["accepted"] for r in read_rows(stopped, "calls") if r["paper_id"] == "p5"] == [False] * 3
    calls.clear()
    with pytest.raises(JudgeAnswerError, match="after 3 answers"):                          # the attempts count over resumes
        run_judge(judge_exp(tag="never"))
    assert calls == []
    sync(monkeypatch, by_text, calls)
    assert is_finished(run_judge(judge_exp(tag="never", max_attempts=4))) and calls == ["p5"]  # raised on the resume: one more call


def test_a_stop_keeps_every_paper_it_has_and_the_resume_asks_only_the_rest(answered, copy_root, judge_exp, monkeypatch):
    """Code review P2-2 (its probe: papers bought twice after a stop): each accepted paper is written as it arrives."""
    calls = []

    def out_of_credit(texts):
        if texts[0] == "Ivy Chen; Jo Kim":
            raise JudgeCallError("HTTP 402: no credit")
        return by_text(texts)
    sync(monkeypatch, out_of_credit, calls)
    with pytest.raises(JudgeCallError, match="HTTP 402"):
        run_judge(judge_exp())
    assert calls[:5] == ["p1", "p2", "p3", "p4", "p5"]                       # p6 may have been under way when p5 failed
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    kept = [r["paper_id"] for r in read_rows(run, "verdicts")]
    assert kept == [p for p in calls if p != "p5"] and kept[:4] == ["p1", "p2", "p3", "p4"] and not is_finished(run)   # every answer received is kept
    first = list(calls)
    calls.clear()
    sync(monkeypatch, by_text, calls)
    assert is_finished(run_judge(judge_exp(workers=3, call_tries=5)))                        # how it is asked may change
    assert sorted(calls) == sorted(set(IDS) - set(first) | {"p5"})                           # only what has no verdict is asked
    assert sorted(r["paper_id"] for r in read_rows(run, "verdicts")) == IDS and read_run_card(run)["calls"] == {"accepted": 6}
    with pytest.raises(RunConfigError, match="other settings \\(max_tokens\\)"):              # what is asked may not
        run_judge(judge_exp(max_tokens=600))


def test_after_a_failure_no_queued_call_is_made(answered, copy_root, judge_exp, monkeypatch):
    """Code review P2-c: a call that fails for good, or an error outside the calls (the files, Ctrl-C), must not let
    the executor run the calls still queued. One worker: at most the call that was under way is still made."""
    calls = []
    sync(monkeypatch, lambda texts: (_ for _ in ()).throw(JudgeCallError("HTTP 402: no credit")) if texts[0] == "Max Other" else by_text(texts),
         calls, delay=0.05)
    with pytest.raises(JudgeCallError, match="HTTP 402"):
        run_judge(judge_exp(tag="stop1"))
    assert calls[:2] == ["p1", "p2"] and len(calls) <= 3                  # never p4, p5, p6
    calls.clear()
    sync(monkeypatch, by_text, calls, delay=0.05)
    real = pipeline.Book.record

    def record(self, pid, source, got, error=None):
        if pid == "p2":
            raise OSError("the disk is full")
        return real(self, pid, source, got, error)
    monkeypatch.setattr(pipeline.Book, "record", record)
    with pytest.raises(OSError, match="disk is full"):
        run_judge(judge_exp(tag="stop2"))
    assert calls[:2] == ["p1", "p2"] and len(calls) <= 3
    stopped = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir() if p.name.endswith("_stop2"))
    assert [r["paper_id"] for r in read_rows(stopped, "verdicts")][0] == "p1"       # what came back before is kept


def test_the_batch_run_submits_polls_and_reads_the_results(answered, copy_root, judge_exp, monkeypatch):
    service = FakeBatches(monkeypatch, by_text)
    run = run_judge(judge_exp(mode="batch"))
    assert is_finished(run) and len(service.submitted) == 2 and service.fetched == ["batch-1", "batch-2"]
    assert [[r["custom_id"] for r in reqs] for _, reqs in service.submitted.values()] == [IDS[:4], IDS[4:]]     # batch_size 4
    assert all(model == "anthropic/claude-sonnet-5.5" and all("model" not in r["body"] for r in reqs)
               for model, reqs in service.submitted.values())
    assert service.looks == {"batch-1": 3, "batch-2": 3}                                     # not known, in progress, completed
    rows = read_rows(run, "verdicts")
    assert sorted(r["paper_id"] for r in rows) == IDS and {r["source"] for r in rows} == {"batch-1", "batch-2"}
    events = read_rows(run, "batches")
    assert all(list(e) == list(BATCH_COLUMNS) for e in events)
    assert [(e["event"], e["batch_id"]) for e in events] == [("submitting", None), ("submitted", "batch-1"), ("submitting", None),
                                                               ("submitted", "batch-2"), ("fetched", "batch-1"), ("fetched", "batch-2")]
    assert events[0]["paper_ids"] == IDS[:4] and events[0]["key"] == events[1]["key"] == events[4]["key"]
    card = read_run_card(run)
    assert card["calls"] == {"accepted": 6} and card["batches"] == {"fetched": 2, "statuses": {"completed": 2}}
    assert card["cost_usd"] == card["cost_batch_usd"] == pytest.approx(0.008) and card["cost_sync_usd"] == 0   # the batches' own cost
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "batches.jsonl.gz", "calls.jsonl.gz", "run.json", "verdicts.jsonl.gz"]


def test_a_batch_answer_that_does_not_fit_or_does_not_come_is_asked_again_in_a_new_batch(answered, copy_root, judge_exp, monkeypatch):
    asked = []

    def reply(texts):
        asked.append(texts[0])
        return "sorry" if texts[0] == "Max Other" and asked.count("Max Other") == 1 else by_text(texts)     # p2's first answer
    service = FakeBatches(monkeypatch, reply, drop=("p6",))                                    # p6's first result is missing
    run = run_judge(judge_exp(mode="batch"))
    assert [[r["custom_id"] for r in reqs] for _, reqs in service.submitted.values()] == [IDS[:4], IDS[4:], ["p2", "p6"]]
    log = {(r["paper_id"], r["attempt"]): r for r in read_rows(run, "calls")}
    assert not log[("p2", 1)]["accepted"] and log[("p2", 1)]["raw"] == "sorry" and log[("p2", 2)]["accepted"]
    assert log[("p6", 1)]["raw"] is None and "no result for this request" in log[("p6", 1)]["error"] and log[("p6", 2)]["accepted"]
    assert read_run_card(run)["calls"] == {"accepted": 6, "refused": 2} and len(log) == 8


def test_a_stopped_batch_run_polls_its_open_batches_instead_of_submitting_again(answered, copy_root, judge_exp, monkeypatch):
    """What must never happen: the same papers submitted, and paid, twice."""
    service = FakeBatches(monkeypatch, by_text)
    monkeypatch.setattr(pipeline.client, "get_batch", lambda bid, net: (_ for _ in ()).throw(JudgeCallError("HTTP 500: down")))
    with pytest.raises(JudgeCallError, match="HTTP 500"):
        run_judge(judge_exp(mode="batch"))
    assert len(service.submitted) == 2
    monkeypatch.setattr(pipeline.client, "get_batch", service.get)
    run = run_judge(judge_exp(mode="batch"))
    assert is_finished(run) and len(service.submitted) == 2 and service.fetched == ["batch-1", "batch-2"]      # none submitted again
    assert sorted(r["paper_id"] for r in read_rows(run, "verdicts")) == IDS


def test_a_submission_whose_id_never_came_back_stops_the_run_until_the_user_says_once_that_it_is_gone(answered, copy_root, judge_exp, monkeypatch):
    """Code review P2-a: the user's word is written down (a dropped row), so later resumes need no flag, and the flag
    can never drop a later submission that the service really took."""
    service = FakeBatches(monkeypatch, by_text)
    monkeypatch.setattr(pipeline.client, "submit_batch", lambda *a: (_ for _ in ()).throw(JudgeCallError("HTTP 502: gateway (not tried again)")))
    with pytest.raises(JudgeCallError, match="not tried again"):
        run_judge(judge_exp(mode="batch"))
    monkeypatch.setattr(pipeline.client, "submit_batch", service.submit)
    with pytest.raises(RunConfigError, match="1 submission\\(s\\) were written .* never came back"):
        run_judge(judge_exp(mode="batch"))
    assert service.submitted == {}
    monkeypatch.setattr(pipeline.client, "get_batch", lambda bid, net: (_ for _ in ()).throw(JudgeCallError("HTTP 500: down")))
    with pytest.raises(JudgeCallError, match="HTTP 500"):
        run_judge(judge_exp(mode="batch"), drop_unconfirmed=True)          # it submits two batches, then stops while polling
    assert len(service.submitted) == 2
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    events = [(e["event"], e["status"]) for e in read_rows(run, "batches")]
    assert events[:2] == [("submitting", None), ("dropped", "the user: it never reached the service (--drop-unconfirmed)")]
    monkeypatch.setattr(pipeline.client, "get_batch", service.get)
    assert is_finished(run_judge(judge_exp(mode="batch")))                # a plain resume: no flag needed, nothing submitted again
    assert len(service.submitted) == 2 and sorted(r["paper_id"] for r in read_rows(run, "verdicts")) == IDS


def test_a_submit_the_service_refused_is_written_as_dropped_at_once(answered, copy_root, judge_exp, monkeypatch):
    """A 402 or 400 at the submit: the service holds nothing, so the papers are simply asked again by the next run."""
    service = FakeBatches(monkeypatch, by_text)
    monkeypatch.setattr(pipeline.client, "submit_batch", lambda *a: (_ for _ in ()).throw(JudgeCallError("HTTP 402: no credit", taken=False)))
    with pytest.raises(JudgeCallError, match="HTTP 402"):
        run_judge(judge_exp(mode="batch"))
    monkeypatch.setattr(pipeline.client, "submit_batch", service.submit)
    run = run_judge(judge_exp(mode="batch"))                              # no --drop-unconfirmed
    assert is_finished(run) and len(service.submitted) == 2
    assert [e["event"] for e in read_rows(run, "batches")][:2] == ["submitting", "dropped"]


def test_results_that_are_not_all_there_stop_the_run_and_nothing_is_bought_again(answered, copy_root, judge_exp, monkeypatch):
    """Code review P1: the results read are counted against the batch's own counts before anything is recorded. One
    entry short (a page not read): the run stops, records nothing of that batch, and the next run reads it whole. No
    paper is taken for unanswered and submitted a second time."""
    service = FakeBatches(monkeypatch, by_text, short=1)
    with pytest.raises(JudgeCallError, match="batch batch-1: 3 results read .* the service counts 4 .*Nothing was recorded"):
        run_judge(judge_exp(mode="batch"))
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    assert not (run / "calls.jsonl").exists() and not (run / "verdicts.jsonl").exists()
    assert [e["event"] for e in read_rows(run, "batches")] == ["submitting", "submitted", "submitting", "submitted"]
    assert is_finished(run_judge(judge_exp(mode="batch")))
    assert len(service.submitted) == 2 and read_run_card(run)["calls"] == {"accepted": 6}     # two batches in all, six answers


@pytest.mark.parametrize("extra, why", [
    (lambda out: dict(out[0]), "4 different papers"),                                          # one paper's result twice
    (lambda out: {**out[0], "custom_id": "p9"}, "1 not of this batch")])                       # a result of no paper of the batch
def test_results_with_a_paper_twice_or_of_another_batch_are_refused(answered, copy_root, judge_exp, monkeypatch, extra, why):
    FakeBatches(monkeypatch, by_text, extra=extra)
    with pytest.raises(JudgeCallError, match=f"5 results read .*{why}"):
        run_judge(judge_exp(mode="batch"))


def test_a_batch_read_twice_records_each_request_once(answered, copy_root, judge_exp, monkeypatch):
    """Code review P3: a run killed after it recorded a batch's results and before the batch's fetched row. The resume
    reads the batch again; the refused answer of p2 is not counted as a second attempt."""
    asked = []

    def reply(texts):
        asked.append(texts[0])
        return "sorry" if texts[0] == "Max Other" and asked.count("Max Other") == 1 else by_text(texts)
    service = FakeBatches(monkeypatch, reply)
    real_event, state = pipeline.Book.event, {"killed": False}

    def event(self, name, key, **kw):
        if name == "fetched" and not state["killed"]:
            state["killed"] = True
            raise KeyboardInterrupt
        return real_event(self, name, key, **kw)
    monkeypatch.setattr(pipeline.Book, "event", event)
    with pytest.raises(KeyboardInterrupt):
        run_judge(judge_exp(mode="batch"))
    run = run_judge(judge_exp(mode="batch"))
    log = [(r["paper_id"], r["attempt"], r["accepted"]) for r in read_rows(run, "calls")]
    assert log.count(("p2", 1, False)) == 1 and ("p2", 2, True) in log and len(log) == 7
    assert len(service.submitted) == 3                                    # the two batches, and p2 alone


def test_a_batch_the_service_never_knows_stops_the_run(answered, copy_root, judge_exp, monkeypatch):
    service = FakeBatches(monkeypatch, by_text)
    def never_known(bid, net):
        service.looks[bid] = service.looks.get(bid, 0) + 1
        assert service.looks[bid] <= 10, "the run goes on looking for a batch the service does not know"   # a run without the bound fails here, not hangs
    monkeypatch.setattr(pipeline.client, "get_batch", never_known)
    with pytest.raises(JudgeCallError, match="batch batch-1 is not known to the service after 3 looks"):
        run_judge(judge_exp(mode="batch"))
    assert service.looks["batch-1"] == 3


def test_a_batch_that_failed_counts_as_an_attempt_of_its_papers(answered, copy_root, judge_exp, monkeypatch):
    service = FakeBatches(monkeypatch, by_text, status="failed")
    with pytest.raises(JudgeAnswerError, match="6 paper\\(s\\) have no usable answer after 2 answers each"):
        run_judge(judge_exp(mode="batch", max_attempts=2, batch_size=6))
    assert len(service.submitted) == 2 and service.fetched == []                             # two rounds; its counts say no result
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    assert all(r["raw"] is None and "the batch is failed" in r["error"] for r in read_rows(run, "calls")) and len(read_rows(run, "calls")) == 12


def test_limit_takes_the_first_papers_into_a_smoke_run_and_the_mode_can_be_named(answered, copy_root, judge_exp, monkeypatch):
    sync(monkeypatch, by_text)
    run = run_judge(judge_exp(mode="batch"), limit=2, mode="sync")
    assert run.name.endswith("_j-smoke2") and read_run_card(run)["written"] == {"judge": 2}
    assert read_run_card(run)["settings"]["mode"] == "sync"
    with pytest.raises(ConfigError, match="mode is one of"):
        run_judge(judge_exp(), mode="later")


def test_the_command_takes_the_run_s_options(monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("judge_run", Path(__file__).resolve().parents[2] / "scripts" / "judge" / "run.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    seen = {}
    monkeypatch.setattr(script, "run_judge", lambda exp, **kw: seen.update(exp=exp, **kw) or "run")
    listing = importlib.util.spec_from_file_location("judge_batches", Path(__file__).resolve().parents[2] / "scripts" / "judge" / "batches.py")
    batches = importlib.util.module_from_spec(listing)
    listing.loader.exec_module(batches)
    monkeypatch.setattr(batches, "account_batches", lambda exp, limit: [{"id": "batch-1", "created_at": 0, "status": "completed"}] * limit)
    assert len(batches.main(["--exp", "judge_starts_all_v3.yaml", "--limit", "2"])) == 2
    assert script.main(["--exp", "e.yaml", "--limit", "5", "--mode", "sync", "--accept-code-change", "a docstring",
                        "--drop-unconfirmed", "--tag", "x"]) == "run"
    assert seen == {"exp": "e.yaml", "limit": 5, "tag": "x", "mode": "sync", "accept_code_change": "a docstring", "drop_unconfirmed": True}


def test_answer_runs_that_do_not_fit_are_refused_before_any_call(answered, copy_root, judge_exp, monkeypatch):
    monkeypatch.setattr(pipeline.client, "chat", lambda body, net: pytest.fail("no call before the answer runs are checked"))
    with pytest.raises(UpstreamError, match="shard 1 of 3 is missing: no run tagged t-s1of3"):
        run_judge(judge_exp(shards=3))
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing"):
        run_judge(judge_exp(answer_tag="other"))


@pytest.mark.parametrize("change, message", [
    ({"effort": "low"}, "unknown keys"), ({"step": "answer"}, "step"), ({"shards": 0}, "shards"), ({"workers": True}, "workers"),
    ({"reasoning_effort": "max"}, "reasoning_effort"), ({"papers": []}, "papers"), ({"judge_model": ""}, "judge_model"),
    ({"prompt": "no_such_prompt.txt"}, "no prompt file"), ({"model": "gpt"}, "unknown model"), ({"mode": "later"}, "mode"),
    ({"timeout_seconds": 0}, "timeout_seconds"), ({"poll_seconds": "x"}, "poll_seconds"), ({"call_tries": 0}, "call_tries"),
    ({"batch_size": 0}, "batch_size"), ({"unknown_looks": 0}, "unknown_looks")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(judge_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(judge_exp(**change))


def test_a_missing_key_is_refused_and_the_design_s_file_loads(judge_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(judge_exp(drop=("max_attempts",)))
    exp = load_experiment("judge_starts_all_v3.yaml")
    assert (exp["answer_tag"], exp["shards"], exp["judge_model"], exp["prompt"], exp["mode"]) == \
        ("starts-all-v3", 40, "anthropic/claude-sonnet-5.5", "judge_candidates_v1.txt", "batch")
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]

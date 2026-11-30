"""The batch way of asking with a fake service (no network, no money): what is submitted, polled and read; what a
stop, a refused or unconfirmed submit, a failed request or batch, and results that are not the batch's do. What must
never happen: a paper submitted, and paid, twice. The candidates are the ``answered`` fixture's (six made-up papers,
4 candidates each, batches of 4 requests)."""

import pytest

from shared_core.common.runs import RunConfigError, is_finished, read_run_card

from starts_choice.judge import pipeline
from starts_choice.judge.client import JudgeCallError
from starts_choice.judge.pipeline import JudgeAnswerError, run_judge
from starts_choice.judge.results import BATCH_COLUMNS

from fakes import IDS, FakeBatches, by_text, read_rows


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


@pytest.mark.parametrize("swap, why", [
    (lambda out: dict(out[0]), "4 results read \\(3 different papers, 0 not of this batch\\)"),
    (lambda out: {**out[0], "custom_id": "p9"}, "4 results read \\(4 different papers, 1 not of this batch\\)")])
def test_results_of_the_right_number_with_a_paper_twice_or_of_another_batch_are_refused(answered, copy_root, judge_exp, monkeypatch, swap, why):
    """Code review N2: the number of results fits the counts, so only the check that they are different papers of this
    batch stops the run; without it the paper whose entry was replaced would be taken for unanswered and bought again."""
    service = FakeBatches(monkeypatch, by_text, swap=swap)
    with pytest.raises(JudgeCallError, match=why):
        run_judge(judge_exp(mode="batch"))
    assert len(service.submitted) == 2
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    assert not (run / "calls.jsonl").exists()


@pytest.mark.parametrize("counts, shown", [
    (lambda c: None, "None"), (lambda c: {}, "{}"), (lambda c: {k: v for k, v in c.items() if k != "failed"}, "'completed': 4"),
    (lambda c: {**c, "completed": "4"}, "'completed': '4'"), (lambda c: {**c, "total": c["total"] + 1}, "'total': 5")])
def test_a_finished_batch_without_its_counts_is_refused_and_nothing_is_bought_again(answered, copy_root, judge_exp, monkeypatch, counts, shown):
    """Code review N1: counts that are missing would read as 0 results expected, every paper of the batch would count
    as unanswered and be submitted, and paid, again. The run stops instead; with the counts back the same command
    reads the batch."""
    service = FakeBatches(monkeypatch, by_text, counts=counts)
    with pytest.raises(JudgeCallError, match="batch batch-1 is completed but its request_counts .* do not say how its 4 requests ended") as e:
        run_judge(judge_exp(mode="batch"))
    assert shown in str(e.value) and service.fetched == [] and len(service.submitted) == 2
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    assert not (run / "calls.jsonl").exists()
    service.counts = lambda c: c
    assert is_finished(run_judge(judge_exp(mode="batch"))) and len(service.submitted) == 2


def test_a_request_the_service_reports_as_failed_is_read_with_the_others_and_asked_again(answered, copy_root, judge_exp, monkeypatch):
    """Code review N2: the results expected are completed + failed. p6's request fails once: its error entry is read
    (2 results for a batch that completed 1), kept as an answer that did not come, and p6 alone is submitted again."""
    service = FakeBatches(monkeypatch, by_text, fail=("p6",))
    run = run_judge(judge_exp(mode="batch"))
    assert [[r["custom_id"] for r in reqs] for _, reqs in service.submitted.values()] == [IDS[:4], IDS[4:], ["p6"]]
    log = {(r["paper_id"], r["attempt"]): r for r in read_rows(run, "calls")}
    assert log[("p6", 1)]["raw"] is None and "overloaded" in log[("p6", 1)]["error"] and log[("p6", 2)]["accepted"] and len(log) == 7
    fetched = [e["request_counts"] for e in read_rows(run, "batches") if e["event"] == "fetched"]
    assert fetched[1] == {"total": 2, "completed": 1, "failed": 1}


def test_the_word_that_a_submission_is_gone_covers_no_later_submission(answered, copy_root, judge_exp, monkeypatch):
    """Code review N2: --drop-unconfirmed speaks of the submissions that were unconfirmed when it was given. One that
    becomes unconfirmed later (in that very run) stops the next plain resume again."""
    service = FakeBatches(monkeypatch, by_text)
    monkeypatch.setattr(pipeline.client, "submit_batch", lambda *a: (_ for _ in ()).throw(JudgeCallError("HTTP 502: gateway (not tried again)")))
    with pytest.raises(JudgeCallError, match="not tried again"):
        run_judge(judge_exp(mode="batch"))
    with pytest.raises(JudgeCallError, match="not tried again"):
        run_judge(judge_exp(mode="batch"), drop_unconfirmed=True)          # the first is declared gone; the new submit fails too
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    assert [e["event"] for e in read_rows(run, "batches")] == ["submitting", "dropped", "submitting"]
    monkeypatch.setattr(pipeline.client, "submit_batch", service.submit)
    with pytest.raises(RunConfigError, match="1 submission\\(s\\) were written .* never came back"):
        run_judge(judge_exp(mode="batch"))
    assert service.submitted == {}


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

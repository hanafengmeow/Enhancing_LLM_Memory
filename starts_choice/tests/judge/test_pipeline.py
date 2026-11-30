"""The judge step with a fake judge (no network, no money): the prompt it sends, the checks on an answer, the rows it
writes, the retries, the resume, and the experiment file's checks. The candidates are the ``answered`` fixture's: the
ordinary pool of the six made-up papers, 4 candidates a paper, in 2 shards."""

import json

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import UpstreamError, is_finished, read_run_card

from starts_choice.judge import pipeline
from starts_choice.judge.pipeline import JudgeAnswerError, load_experiment, parse_answer, prompt_text, run_judge
from starts_choice.judge.results import LABELS, VERDICT_COLUMNS, load_verdicts, run_readme

JUDGE = dict(description="test", step="judge", model="qwen3-32b", tag="j", answer_tag="t", shards=2, papers=["papers_tune.jsonl"],
             judge_model="anthropic/claude-haiku-5.5", prompt="judge_candidates_v1.txt", reasoning_effort="low",
             max_tokens=500, max_attempts=3, batch_size=4, workers=2)


@pytest.fixture
def judge_exp(tmp_path):
    def write(name="judge_j.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**JUDGE, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


LETTER = {"names": "N", "names_plus_text": "T", "no_names": "X", "broken": "B"}


def _answer(labels, names=None):
    """A judge's answer in its compact form: "0N 1T ..." and the names of the candidates coded T."""
    return json.dumps({"codes": " ".join(f"{i}{LETTER.get(lab, lab)}" for i, lab in enumerate(labels)),
                       "names": [{"n": i, "names": v} for i, v in (names or {}).items()]})


def _fake(monkeypatch, reply, calls=None):
    """client.chat replaced: ``reply(texts)`` gives the answer text for the candidates' texts read from the prompt."""
    def chat(body, **kw):
        prompt = body["messages"][0]["content"]
        texts = [json.loads(line)["text"] for line in prompt.splitlines() if line.startswith('{"n": ')]
        if calls is not None:
            calls.append(body)
        return {"text": reply(texts), "finish_reason": "stop", "model": body["model"], "id": f"gen-{len(texts)}",
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001}}
    monkeypatch.setattr(pipeline.client, "chat", chat)


def _by_text(texts):
    """A judge that reads the made-up candidates as a person would: an empty text is no_names, the rest are names."""
    return _answer(["no_names" if not t.strip() else "names" for t in texts])


def test_the_prompt_frames_each_candidate_as_a_json_line():
    """A candidate's own quotes, line breaks and numbers cannot be read as the frame: each is one JSON object a line."""
    text = prompt_text("{n} texts:\n{candidates}", ['Ann Lee; "Bo" Park', "line one\nline two", "3: Cy Diaz"])
    lines = text.splitlines()
    assert lines[0] == "3 texts:" and len(lines) == 4
    assert [json.loads(line) for line in lines[1:]] == [{"n": 0, "text": 'Ann Lee; "Bo" Park'},
                                                         {"n": 1, "text": "line one\nline two"}, {"n": 2, "text": "3: Cy Diaz"}]


def test_an_answer_is_accepted_only_when_it_codes_every_candidate_once_in_order():
    labels, names = parse_answer(_answer(["names", "names_plus_text", "no_names", "broken"], {1: ["Ann Lee", "Bo Park"]}), 4)
    assert labels == ["names", "names_plus_text", "no_names", "broken"] and names == [None, ["Ann Lee", "Bo Park"], None, None]
    assert parse_answer('{"codes": " 0N   1B ", "names": []}', 2) == (["names", "broken"], [None, None])   # any white space between items
    kept = _answer(["names"], {0: ["Ann Lee"]})                                    # names for another code are not kept
    assert parse_answer(kept, 1) == (["names"], [None])
    ten = parse_answer(_answer(["names"] * 12), 12)                                # two-digit numbers
    assert ten == (["names"] * 12, [None] * 12)
    for bad, why in [("not json", "no JSON"), ('{"other": 1}', "no JSON"), ('{"codes": 3, "names": []}', "not a string"),
                     ('{"codes": "0N 1N", "names": {}}', "not a list"),
                     (_answer(["names"]), "1 items, not the numbers 0 to 1"),                            # one item for two candidates
                     ('{"codes": "0N 0N", "names": []}', "not the numbers 0 to 1 in order"),            # 0 twice, 1 missing
                     ('{"codes": "1N 0N", "names": []}', "in order"),                                   # out of order
                     ('{"codes": "0N 1Q", "names": []}', "each with one of N/T/X/B"),
                     ('{"codes": "0N 1", "names": []}', "each with one of"), ('{"codes": "N N", "names": []}', "in order"),
                     (_answer(["names", "names_plus_text"]), "coded T without its names"),
                     (_answer(["names", "names_plus_text"], {1: [" "]}), "coded T without its names"),
                     (_answer(["names", "names_plus_text"], {0: ["Ann Lee"]}), "candidate 1: coded T without its names")]:
        with pytest.raises(ValueError, match=why):
            parse_answer(bad, 2)


def test_the_run_end_to_end_with_a_fake_judge(answered, copy_root, judge_exp, monkeypatch):
    calls = []
    _fake(monkeypatch, _by_text, calls)
    run = run_judge(judge_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_j")
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "run.json", "verdicts.jsonl.gz"]
    rows = list(iter_jsonl_resume(run / "verdicts.jsonl"))
    assert [r["paper_id"] for r in rows] == ["p1", "p2", "p3", "p4", "p5", "p6"]             # the inputs' order
    assert all(list(r) == list(VERDICT_COLUMNS) and r["n_candidates"] == 4 and r["pool"] == "ordinary" and r["attempts"] == 1
               for r in rows)
    assert [r["batch_index"] for r in rows] == [0, 0, 0, 0, 1, 1]
    p4 = rows[3]                                         # its 4th stored sample is the empty text
    assert p4["labels"] == ["names", "names", "names", "no_names"] and p4["names"] == [None] * 4
    assert json.loads(p4["raw"]) == {"codes": "0N 1N 2N 3X", "names": []}
    assert len(calls) == 6 and all(c["model"] == "anthropic/claude-haiku-5.5" and c["max_tokens"] == 500
                                   and c["reasoning"] == {"effort": "low"} and c["response_format"]["json_schema"]["strict"]
                                   for c in calls)
    sent = "\n".join(c["messages"][0]["content"] for c in calls)
    assert "Ann Lee; Bo Park" in sent and "Tree-structured" not in sent and "Di Evans" not in sent    # no title, no true author
    card = read_run_card(run)
    assert card["written"] == {"judge": 6} and card["label_counts"] == {"names": 23, "no_names": 1}
    assert card["cost_usd"] == pytest.approx(0.006) and card["tokens"] == {"prompt_tokens": 600, "completion_tokens": 120}
    assert card["settings"]["judge_model"] == "anthropic/claude-haiku-5.5" and len(card["upstream_runs"]) == 2
    assert card["inputs"][-1]["file"].endswith("judge_candidates_v1.txt")
    assert (run / "README.md").read_text() == run_readme(card) and "labels: {'names': 23, 'no_names': 1}" in run_readme(card)
    got = load_verdicts(run)
    assert list(got["verdicts"]) == [r["paper_id"] for r in rows] and set(got["verdicts"]["p1"]["labels"]) <= set(LABELS)
    monkeypatch.setattr(pipeline.client, "chat", lambda body, **kw: pytest.fail("a complete run calls nobody"))
    assert run_judge(judge_exp()) == run


def test_an_answer_that_does_not_fit_is_asked_again_and_then_the_run_stops(answered, copy_root, judge_exp, monkeypatch):
    seen = {"n": 0}

    def flaky(texts):
        seen["n"] += 1
        return "sorry" if seen["n"] == 1 else _by_text(texts)                      # the first call of the run does not parse
    _fake(monkeypatch, flaky)
    run = run_judge(judge_exp(tag="again", batch_size=6, workers=1))
    rows = list(iter_jsonl_resume(run / "verdicts.jsonl"))
    assert [r["attempts"] for r in rows] == [2, 1, 1, 1, 1, 1]
    _fake(monkeypatch, lambda texts: _answer(["names"] * 3))                       # always one entry short
    with pytest.raises(JudgeAnswerError, match="paper p1: no usable answer in 3 calls; the last: 3 items"):
        run_judge(judge_exp(tag="never", workers=1))


def test_a_stopped_run_resumes_at_the_first_batch_not_complete(answered, copy_root, judge_exp, monkeypatch):
    asked = []

    def stops_at_p5(texts):
        asked.append(texts[0])
        if texts[0].startswith("Ivy Chen"):                                        # p5's first sample: the second batch
            raise RuntimeError("the network went away")
        return _by_text(texts)
    _fake(monkeypatch, stops_at_p5)
    with pytest.raises(RuntimeError, match="network went away"):
        run_judge(judge_exp(workers=1))
    first = len(asked)
    _fake(monkeypatch, lambda texts: asked.append(texts[0]) or _by_text(texts))
    run = run_judge(judge_exp(workers=1))
    assert is_finished(run) and len(asked) - first == 2                            # only p5 and p6 were asked again
    assert [r["paper_id"] for r in iter_jsonl_resume(run / "verdicts.jsonl")] == ["p1", "p2", "p3", "p4", "p5", "p6"]


def test_limit_takes_the_first_papers_into_a_smoke_run(answered, copy_root, judge_exp, monkeypatch):
    _fake(monkeypatch, _by_text)
    run = run_judge(judge_exp(), limit=2)
    assert run.name.endswith("_j-smoke2") and read_run_card(run)["written"] == {"judge": 2}


def test_answer_runs_that_do_not_fit_are_refused_before_any_call(answered, copy_root, judge_exp, monkeypatch):
    monkeypatch.setattr(pipeline.client, "chat", lambda body, **kw: pytest.fail("no call before the answer runs are checked"))
    with pytest.raises(UpstreamError, match="shard 1 of 3 is missing: no run tagged t-s1of3"):
        run_judge(judge_exp(shards=3))
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing"):
        run_judge(judge_exp(answer_tag="other"))


@pytest.mark.parametrize("change, message", [
    ({"effort": "low"}, "unknown keys"), ({"step": "answer"}, "step"), ({"shards": 0}, "shards"), ({"workers": True}, "workers"),
    ({"reasoning_effort": "max"}, "reasoning_effort"), ({"papers": []}, "papers"), ({"judge_model": ""}, "judge_model"),
    ({"prompt": "no_such_prompt.txt"}, "no prompt file"), ({"model": "gpt"}, "unknown model")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(judge_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(judge_exp(**change))


def test_a_missing_key_is_refused_and_the_design_s_file_loads(judge_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(judge_exp(drop=("max_attempts",)))
    exp = load_experiment("judge_starts_all_v3.yaml")
    assert (exp["answer_tag"], exp["shards"], exp["judge_model"], exp["prompt"]) == \
        ("starts-all-v3", 40, "anthropic/claude-sonnet-5.5", "judge_candidates_v1.txt")
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]

"""The model's own greedy answer (common.greedy.greedy_baseline): the stored one for the input files' model, candidate 0
of the answer runs a lists run read for any other model, and the refusals. The evaluate tests run it end to end on
real (hand-written) answer runs; here ``load_greedy`` is replaced to show each rule alone."""

import pytest

from shared_core.common.runs import UpstreamError

from starts_choice.common import greedy
from starts_choice.common.greedy import greedy_baseline

PAPERS = [{"paper_id": "p1", "greedy_text": "Zed Nobody", "greedy_finish": "stop"},
          {"paper_id": "p2", "greedy_text": "Ann Lee", "greedy_finish": "length"}]
LISTS = {"settings": {"answer_tag": "s", "shards": 2, "answer_runs": ["answer/a1", "answer/a2"]}}


def _fake(monkeypatch, runs=("answer/a1", "answer/a2"), sha=("aa",)):
    calls = []

    def load(tag, shards, model, ids):
        calls.append((tag, shards, model, ids))
        return {"runs": list(runs), "settings": {"papers_sha256": list(sha)},
                "greedy": {"p1": {"text": "Bo Park", "finish_reason": "stop"}, "p2": {"text": "Cy Diaz", "finish_reason": "stop"}}}
    monkeypatch.setattr(greedy, "load_greedy", load)
    return calls


def test_the_greedy_source_name_lives_here_and_common_imports_no_step_after_it():
    """Review fix (layering): FROM_INPUTS is defined in common/greedy.py and evaluate.results imports it back under the
    same name; common/greedy.py imports nothing from the evaluate step."""
    import inspect

    from starts_choice.evaluate import results as evaluate_results
    assert greedy.FROM_INPUTS == "inputs" and evaluate_results.FROM_INPUTS is greedy.FROM_INPUTS
    assert "evaluate" not in "".join(line for line in inspect.getsource(greedy).splitlines() if line.startswith(("from", "import")))


def test_the_inputs_model_keeps_the_stored_answer(monkeypatch):
    calls = _fake(monkeypatch)
    assert greedy_baseline("qwen3-32b", LISTS, PAPERS, ["aa"]) == (PAPERS, "inputs")
    assert calls == []


def test_another_model_takes_candidate_0_of_the_answer_runs_the_lists_run_read(monkeypatch):
    calls = _fake(monkeypatch)
    papers, source = greedy_baseline("qwen2.5-72b", LISTS, PAPERS, ["aa"])
    assert calls == [("s", 2, "qwen2.5-72b", ["p1", "p2"])] and source == ["answer/a1", "answer/a2"]
    assert [(p["greedy_text"], p["greedy_finish"]) for p in papers] == [("Bo Park", "stop"), ("Cy Diaz", "stop")]


def test_other_answer_runs_or_other_input_files_are_refused(monkeypatch):
    _fake(monkeypatch, runs=("answer/a1", "answer/b2"))
    with pytest.raises(UpstreamError, match="the lists run read the answer runs"):
        greedy_baseline("qwen2.5-72b", LISTS, PAPERS, ["aa"])
    _fake(monkeypatch, sha=("bb",))
    with pytest.raises(UpstreamError, match="sha256"):
        greedy_baseline("qwen2.5-72b", LISTS, PAPERS, ["aa"])

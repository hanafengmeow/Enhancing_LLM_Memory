"""The people step's refusals of a lists run that does not fit (pipeline.run_people): another tag, other input files
or papers, two complete runs of the tag; since 2026-12-09 also a lists run without its candidates.jsonl.gz, one whose
candidates are not what its run.json recorded, and one whose candidates and options disagree (options.members_problem).
Nothing is written then."""

import json

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import UpstreamError

from starts_choice.people.pipeline import run_people


def read(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))


def test_a_lists_run_that_does_not_fit_is_refused(lists_run, people_exp, data_root, worked_lists):
    lists_run({**worked_lists, "p9": [(["Zed Nobody"], [0], [0])]}, tag="s")                # a paper the input files do not hold
    with pytest.raises(UpstreamError, match="0 complete runs tagged l"):                   # the run tagged s is another tag
        run_people(people_exp())
    with pytest.raises(UpstreamError, match="a run of 6 papers \\(1 of them not in the input files\\)"):
        run_people(people_exp(lists_tag="s"))
    lists = lists_run()
    card = json.loads((lists / "run.json").read_text())

    def with_card(**change):
        (lists / "run.json").write_text(json.dumps({**card, **change}))
    with_card(inputs=[{**card["inputs"][0], "sha256": "0" * 64}])
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\['00000000'\\], the input files read here"):
        run_people(people_exp())
    with_card(inputs=[])
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\[\\]"):
        run_people(people_exp())
    with_card(settings={**card["settings"], "n_papers": 5})
    with pytest.raises(UpstreamError, match="a run of 5 papers \\(0 of them not in the input files\\), the input files hold 6"):
        run_people(people_exp())
    with_card(status="started")
    with pytest.raises(UpstreamError, match="0 complete runs tagged l"):
        run_people(people_exp())
    with_card()
    second = lists_run(tag="l", date="2026-01-01")                                         # two complete runs of the tag
    with pytest.raises(UpstreamError, match="2 complete runs tagged l"):
        run_people(people_exp())
    assert second != lists
    assert not (data_root / "data" / "runs" / "people").exists()                           # nothing was written


@pytest.mark.parametrize("change, message", [
    (lambda c: [r.update(option=None, out="flagged") for r in c if (r["paper_id"], r["candidate"]) == ("p1", 1)],
     "paper p1: the options' members and the candidates' option numbers disagree for the candidates \\[1\\]"),
    (lambda c: [r.update(option=3) for r in c if (r["paper_id"], r["candidate"]) == ("p3", 1)],
     "paper p3: .* disagree for the candidates \\[1\\] \\(members: \\[2\\], candidates.jsonl: \\[3\\]\\)"),
    (lambda c: [r.update(names=["Bo Park", "Ann Lee"]) for r in c if (r["paper_id"], r["candidate"]) == ("p1", 0)],
     "paper p1: option 1: its names \\['Ann Lee', 'Bo Park'\\] are not the names of its shown candidate 0"),
    (lambda c: [c.remove(r) for r in list(c) if r["paper_id"] == "p5"],
     "paper p5: the options' members and the candidates' option numbers disagree for the candidates \\[0, 1, 2, 3\\]")])
def test_a_lists_run_whose_candidates_and_options_disagree_is_refused(lists_run, people_exp, data_root, change, message):
    """The candidates' option numbers must be the options' members and the shown candidate's names the option's names
    (options.members_problem); otherwise the lists run does not fit and nothing is written. The run card's counts are
    made to fit the changed file, so only the disagreement is refused."""
    from shared_core.common.files import compress_jsonl, write_jsonl
    lists = lists_run()
    rows = read(lists, "candidates")
    change(rows)
    (lists / "candidates.jsonl.gz").unlink()
    compress_jsonl(write_jsonl(lists / "candidates.jsonl", rows))
    card = json.loads((lists / "run.json").read_text())
    (lists / "run.json").write_text(json.dumps({**card, "written": {**card["written"], "candidates": len(rows),
                                                                    "papers": len({r["paper_id"] for r in rows})}}))
    with pytest.raises(UpstreamError, match=f"lists/{lists.name}: {message}"):
        run_people(people_exp())
    assert not (data_root / "data" / "runs" / "people").exists()


def test_a_lists_run_without_its_candidates_or_with_another_count_is_refused(lists_run, people_exp, data_root):
    """The spellings come from the lists run's candidates.jsonl: a lists run without it (not fetched) is refused, as
    one whose run.json recorded another number of candidates."""
    lists = lists_run()
    card = json.loads((lists / "run.json").read_text())
    (lists / "run.json").write_text(json.dumps({**card, "written": {**card["written"], "candidates": 99}}))
    with pytest.raises(UpstreamError, match="candidates of 6 papers, run.json recorded 99 of 6"):
        run_people(people_exp())
    (lists / "run.json").write_text(json.dumps(card))
    (lists / "candidates.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="has no candidates.jsonl.gz here; fetch it"):
        run_people(people_exp())
    assert not (data_root / "data" / "runs" / "people").exists()

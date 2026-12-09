"""What the people tests share: the experiment file a test writes, a lists run written by hand (no model, no judge:
its options are the worked example LISTED; every distinct spelling of a paper becomes an option, nothing merged), and a
lists run made by the lists step itself."""

import json

import pytest

PEOPLE = dict(description="test", step="people", model="qwen3-32b", tag="n", papers=["papers_tune.jsonl"], lists_tag="l",
              show="all", rank_by=None)
# The options of a lists run on the six made-up papers, per paper in the order of their numbers: (names, people, members).
# ``people`` is what a lists run writes: the list's person numbers sorted, one per name but not in the names' order.
#   p1: the plain case. Ann Lee is in the options 1 and 3, written by the candidates 0, 1 and 3.
#   p2: one person in three spellings ("Len Bass", "L. Bass", "Leonard Bass"), two of them in option 3: three options,
#       one recorded person.
#   p3: a tie (A One and D Four are each named by one candidate; A One was written first), and an option whose names
#       are not in the order of its people: "D Four, C Three" with the people [2, 3] (C Three is person 2).
#   p4: no option in the lists run.
#   p5: one option of two people, written by all four candidates.
#   p6: one person.
LISTED = {
    "p1": [(["Ann Lee", "Bo Park"], [0, 1], [0, 1]), (["Quin Wrong"], [2], [2]), (["Ann Lee"], [0], [3])],
    "p2": [(["Len Bass", "Paul Clements"], [0, 1], [0, 2]), (["L. Bass", "Rick Kazman"], [0, 2], [1]),
           (["Leonard Bass", "L. Bass", "Paul Clements"], [0, 0, 1], [3])],
    "p3": [(["A One"], [0], [0]), (["B Two", "C Three"], [1, 2], [1, 2]), (["D Four", "C Three"], [2, 3], [3])],
    "p5": [(["Ivy Chen", "Jo Kim"], [0, 1], [0, 1, 2, 3])],
    "p6": [(["Lou Reed"], [0], [0])],
}


def option_rows(options: dict) -> list[dict]:
    """The rows of a lists run's options.jsonl for ``options`` ({paper: [(names, people, members), ...]})."""
    return [{"paper_id": pid, "option": i, "text": ", ".join(names), "names": names, "people": people, "members": members,
             "shown": members[0], "repeats_removed": 0, "flags": []}
            for pid, rows in options.items() for i, (names, people, members) in enumerate(rows, 1)]


@pytest.fixture
def worked_lists():
    """A copy of LISTED a test may change: {paper: [(names, people, members), ...]}, what ``lists_run`` takes."""
    import copy
    return copy.deepcopy(LISTED)


@pytest.fixture
def worked_options():
    """LISTED as a lists run's loader gives it: {paper: [option rows in the order of their numbers]}."""
    out = {}
    for r in option_rows(LISTED):
        out.setdefault(r["paper_id"], []).append(r)
    return out


@pytest.fixture
def people_exp(tmp_path):
    """``write(name="people_n.yaml", drop=(), **change)``: a people experiment file (PEOPLE with ``change``, without
    the keys of ``drop``); its path."""
    def write(name="people_n.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**PEOPLE, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


@pytest.fixture
def lists_run(data_root, input_rows, write_rows):
    """``make(options=LISTED, tag="l", n_papers=6, inputs=None, date=None)``: the input file papers_tune.jsonl of the
    six made-up papers and a complete lists run of them written by hand (options.jsonl.gz and the run card a people
    run reads: the input file's entry, n_papers, the written counts; ``n_papers``, ``inputs``: what the card says
    instead; ``date``: the run folder's date, today's when None). Returns the run folder."""
    from shared_core.common.files import compress_jsonl, write_jsonl
    from shared_core.common.runs import COMPLETE, file_entry, new_run_dir, write_run_card

    def make(options=None, tag="l", n_papers=6, inputs=None, date=None):
        papers = write_rows(data_root / "data" / "inputs" / "papers_tune.jsonl", input_rows())
        rows = option_rows(LISTED if options is None else options)
        run = new_run_dir("lists", "qwen3-32b", tag, date=date)
        compress_jsonl(write_jsonl(run / "options.jsonl", rows))
        write_run_card(run, status=COMPLETE, settings={"model": "qwen3-32b", "n_papers": n_papers},
                       inputs=[file_entry(papers)] if inputs is None else inputs,
                       written={"options": len(rows), "papers_with_options": len({r["paper_id"] for r in rows})})
        return run
    return make


@pytest.fixture
def listed(judged, lists_exp):
    """``lists(**judge)``: a complete lists run (tag l) made by the lists step on the copied data root, after a fake
    judge run; its folder."""
    from starts_choice.lists.pipeline import run_lists

    def lists(**judge):
        judged(**judge)
        return run_lists(lists_exp())
    return lists

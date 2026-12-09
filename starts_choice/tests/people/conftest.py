"""What the people tests share: the experiment file a test writes, a lists run written by hand (no model, no judge:
its options are the worked example LISTED, its candidates' names given where they differ from their option's; every
distinct spelling a candidate in an option wrote becomes an option, nothing merged), and a lists run made by the lists
step itself."""

import json

import pytest

PEOPLE = dict(description="test", step="people", model="qwen3-32b", tag="n", papers=["papers_tune.jsonl"], lists_tag="l",
              show="all", rank_by=None)
# The options of a lists run on the six made-up papers, per paper in the order of their numbers: (names, people, members).
# ``people`` is what a lists run writes: the list's person numbers sorted, one per name but not in the names' order.
# The shown candidate is the first member, unless a fourth item names it.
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


IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]                    # the papers of the input file (tests/conftest.PAPERS)
# What candidates wrote where it is not their option's names: {paper: {candidate: names}}. A member not named here wrote
# its option's names; a candidate named here that is no member is in no option (a flagged list: its names stay out).
# The Kato paper (lists run lists/2026-12-01_qwen3-32b_starts-all-v3, paper fb36e824e30ba656d693498dcaf11347ee879980,
# option 2): the option shows candidate 1's "Takashi Kato, Shigeo Asano"; its members 18, 22 and 28 wrote three other
# Katos, which the option does not show. Candidate 5's "Tadashi Kato" is in a flagged list. Tests put it in place of p6.
# The flags a lists run of the design excludes (lists_starts_*_v3.yaml), recorded in its settings.exclude_flags.
EXCLUDE = ("one_token_name", "initials_only_name", "no_letter_name", "comma_in_name", "and_word", "digit", "symbol",
           "non_latin", "invisible_removed")
KATO = [(["Ken Ito"], [0], [0]), (["Takashi Kato", "Shigeo Asano"], [1, 2], [1, 18, 22, 28])]
KATO_WRITTEN = {18: ["Teruhiko Kato", "Shigeo Asano"], 22: ["Tsuneo Kato", "Shigeo Asano"],
                28: ["Takeo Kato", "Shigeo Asano"], 5: ["Tadashi Kato", "Shigeo Asano"]}


def option_rows(options: dict) -> list[dict]:
    """The rows of a lists run's options.jsonl for ``options`` ({paper: [(names, people, members[, shown]), ...]})."""
    return [{"paper_id": pid, "option": i, "text": ", ".join(row[0]), "names": row[0], "people": row[1], "members": row[2],
             "shown": row[3] if len(row) > 3 else row[2][0], "repeats_removed": 0, "flags": []}
            for pid, rows in options.items() for i, row in enumerate(rows, 1)]


def candidate_rows(options: dict, written: dict | None = None) -> list[dict]:
    """The rows of a lists run's candidates.jsonl for ``options`` (as option_rows takes them) and ``written`` ({paper:
    {candidate: names}}, as KATO_WRITTEN for one paper): per paper (IDS, then the others of ``options``) the candidates 0 to the highest
    member or written one; a member wrote ``written``'s names or else its option's, a written one that is no member is
    in no option (out: flagged), and any other is a candidate the judge did not keep (out: label)."""
    written = written or {}
    rows = []
    for pid in [*IDS, *(p for p in options if p not in IDS)]:
        member = {m: (i, names) for i, (names, _, members, *_) in enumerate(options.get(pid, []), 1) for m in members}
        mine = written.get(pid, {})
        for c in range(max([*member, *mine], default=0) + 1):
            option, names = member.get(c, (None, mine.get(c, [])))
            names = mine.get(c, names)
            kept = bool(names)
            rows.append({"paper_id": pid, "candidate": c, "label": "names" if kept else "no_names", "kept": kept,
                         "used_text": "; ".join(names) if kept else None, "finish_reason": "stop", "names": names,
                         "option": option, "out": None if option else "flagged" if kept else "label"})
    return rows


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
def kato():
    """``(options, written)``: copies of KATO and KATO_WRITTEN, the Kato paper's options and what its candidates wrote."""
    import copy
    return copy.deepcopy(KATO), copy.deepcopy(KATO_WRITTEN)


@pytest.fixture
def worked_candidates():
    """The candidates of LISTED as a lists run's loader gives them: {paper: [candidate rows in the order of their
    numbers]}, each member writing its option's names."""
    out = {}
    for r in candidate_rows(LISTED):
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
    """``make(options=LISTED, tag="l", n_papers=6, inputs=None, date=None, written=None)``: the input file
    papers_tune.jsonl of the six made-up papers and a complete lists run of them written by hand (options.jsonl.gz,
    candidates.jsonl.gz (candidate_rows, with ``written``) and the run card a people run reads: the input file's entry,
    n_papers, the written counts; ``n_papers``, ``inputs``: what the card says instead; ``date``: the run folder's date,
    today's when None). Returns the run folder."""
    from shared_core.common.files import compress_jsonl, write_jsonl
    from shared_core.common.runs import COMPLETE, file_entry, new_run_dir, write_run_card

    def make(options=None, tag="l", n_papers=6, inputs=None, date=None, written=None, exclude=EXCLUDE):
        papers = write_rows(data_root / "data" / "inputs" / "papers_tune.jsonl", input_rows())
        options = LISTED if options is None else options
        rows, candidates = option_rows(options), candidate_rows(options, written)
        run = new_run_dir("lists", "qwen3-32b", tag, date=date)
        compress_jsonl(write_jsonl(run / "options.jsonl", rows))
        compress_jsonl(write_jsonl(run / "candidates.jsonl", candidates))
        write_run_card(run, status=COMPLETE, settings={"model": "qwen3-32b", "n_papers": n_papers,
                                                             "exclude_flags": list(exclude)},
                       inputs=[file_entry(papers)] if inputs is None else inputs,
                       written={"papers": len({r["paper_id"] for r in candidates}), "candidates": len(candidates),
                                "options": len(rows), "papers_with_options": len({r["paper_id"] for r in rows})})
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

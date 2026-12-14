"""gen_select_rows.py: the section's values are checked; a choose run's rows are read by paper, cut down to the columns
scoring needs; the group file is read line by line and hands over the names the question showed; a paper not asked
gets the options its question would have shown; every run, file or row that does not fit is refused, and a missing
group file is never fetched; gen-select's results modules are imported only when a gen-select run is named."""

import gzip
import json
import subprocess
import sys

import pytest
from gen_select_runs import LISTS, PAPER_TABLE, PAPERS_FILE, group_line, write_papers
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, PAPERS

from analysis.score.rows.gen_select_rows import COLUMNS, KEYS, answers_by_paper, check_section, load_rows, source

SPEC = {"folder": "gen_select", "choose_run": "choose/c", "paper_table": PAPER_TABLE}
ASKED = {pid: ["1", "2"] for pid in IDS if pid != "p4"}                 # the list question: p4 has one list, not asked
NAMES_ASKED = {**{pid: ["1", "none"] for pid in IDS}, "p4": ["1"]}      # the names question: p4 has one name, one order


def _load(spec=SPEC, question="lists"):
    return load_rows(spec, "qwen3-32b", question)


@pytest.mark.parametrize("change", [{"folder": "analysis"}, {"folder": "nowhere"}, {"choose_run": "group/c"}, {"choose_run": "choose/"},
                                    {"choose_run": None}, {"choose_run": "c"}, {"paper_table": "starts_choice"},
                                    {"paper_table": {"folder": "starts_choice"}}, {"paper_table": {**PAPER_TABLE, "inputs": []}},
                                    {"paper_table": {**PAPER_TABLE, "folder": "analysis"}}, {"paper_table": {**PAPER_TABLE, "shards": 3}}])
def test_a_section_with_a_wrong_value_is_refused(change):
    assert tuple(SPEC) == KEYS
    check_section(SPEC, "x.yaml")
    with pytest.raises(ConfigError):
        check_section({**SPEC, **change}, "x.yaml")


def test_the_rows_of_a_choose_run_by_paper(gensel, starts):
    """Two options a paper (the top 2 of p1's three lists), two orders: order 0 shows them as ranked, order 1 the
    other way round. p4 has one list and was not asked: no entry."""
    group = gensel.group("g")
    choose = gensel.choose("c", group, "lists", ASKED)
    got = _load()
    assert sorted(got["questions"]) == ["p1", "p2", "p3", "p5", "p6"] and [p["paper_id"] for p in got["papers"]] == IDS
    assert got["questions"]["p1"] == [
        {"paper_id": "p1", "order": 0, "shift": 0, "shown": [0, 1], "n_options": 2, "generated_text": "1", "finish_reason": "stop"},
        {"paper_id": "p1", "order": 1, "shift": 1, "shown": [1, 0], "n_options": 2, "generated_text": "2", "finish_reason": "stop"}]
    assert all(tuple(r) == COLUMNS for rows in got["questions"].values() for r in rows)
    assert (got["choose_run"], got["group_run"], got["question"], got["options"], got["rule"], got["n_orders"]) == (
        choose, group, "lists", 2, "total_probability", 2)
    assert got["folder"] == "starts_choice" and got["run_folder"] == "gen_select" and got["papers_sha256"] == starts.sha
    assert [e["file"] for e in got["inputs"]] == ["starts_choice/data/inputs/papers_all.jsonl", f"analysis/data/inputs/{PAPERS_FILE}"]
    assert got["papers"][0]["authors"] == ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"] and got["papers"][0]["greedy_finish"] == "stop"


def test_the_names_the_question_showed_paper_by_paper(gensel):
    """The reader of a paper gets its rows and, for every option shown, the names as the question showed them: p2's
    list "Eve Stone." without its final full stop; p1's third list was not among the top 2 and is not handed over;
    p4, not asked, gets no row and its one list. ``source`` wraps the answers as every source's ``load`` returns."""
    gensel.choose("c", gensel.group("g"), "lists", ASKED)
    rows, seen = _load(), {}

    def read(questions, names):
        seen[questions[0]["paper_id"] if questions else "p4"] = (len(questions), names)
        return ["an answer"] * max(len(questions), 1)
    answers = answers_by_paper(rows, read)
    assert seen["p1"] == (2, {0: ["Zed Nobody", "Ann Lee"], 1: ["Ann Lee", "Bo Park"]})
    assert seen["p2"] == (2, {0: ["Max Other"], 1: ["Eve Stone"]}) and seen["p4"] == (0, {0: ["Pat Guess"]})
    assert list(answers) == list(LISTS) and answers["p4"] == ["an answer"] and answers["p1"] == ["an answer"] * 2
    got = source("some_kind", rows, answers, {"reading": "r"})
    assert got["orders"] == {"p1": 2, "p2": 2, "p3": 2, "p4": 0, "p5": 2, "p6": 2} and got["read_ids"] == IDS and got["partial"] is None
    assert got["settings"] == {"choose_run": "choose/c", "group_run": "group/g", "question": "lists", "options": 2, "rule": "total_probability",
                               "n_orders": 2, "papers_asked": 5, "papers_not_asked": 1, "reading": "r"}
    assert got["upstream_runs"] == ["choose/c", "group/g"] and got["answer_runs"] is None and got["readers"] == {}
    assert (got["kind"], got["folder"], got["answers"], got["inputs"], got["papers_sha256"]) == (
        "some_kind", "starts_choice", answers, rows["inputs"], rows["papers_sha256"])


def test_the_names_question_shows_people(gensel):
    """The top 3 people of a paper in the order first written; p4's one name is one option asked in one order (a
    question of n options has min(n, n_orders) rotations); a paper without any name is not asked."""
    lists = {**LISTS, "p6": []}
    group = gensel.group("g", lists)
    gensel.choose("c", group, "names", {k: v for k, v in NAMES_ASKED.items() if k != "p6"}, options=3, lists=lists)
    rows, seen = _load(question="names"), {}
    answers_by_paper(rows, lambda questions, names: seen.setdefault(len(seen), (questions, names)))
    by_paper = {(q[0]["paper_id"] if q else "p6"): (len(q), names) for q, names in seen.values()}
    assert by_paper["p1"] == (2, {0: ["Zed Nobody"], 1: ["Ann Lee"], 2: ["Bo Park"]})          # Cy Diaz is person 3: not in the top 3
    assert by_paper["p4"] == (1, {0: ["Pat Guess"]}) and by_paper["p6"] == (0, {}) and by_paper["p2"][1] == {0: ["Max Other"], 1: ["Eve Stone"]}
    assert [r["shown"] for r in rows["questions"]["p1"]] == [[0, 1, 2], [1, 2, 0]]


def test_a_choose_run_that_does_not_fit_is_refused(gensel):
    group = gensel.group("g")
    with pytest.raises(UpstreamError, match="choose/c: no complete choose run there"):
        _load()
    gensel.choose("c", group, "lists", ASKED)
    gensel.choose("started", group, "lists", ASKED, status="started")
    gensel.choose("other-model", group, "lists", ASKED, model="qwen2.5-72b")
    gensel.choose("share", group, "lists", ASKED, settings={"paper_fraction": 0.1})
    for run, question, message in (("choose/started", "lists", "no complete choose run there \\(run.json status 'started'\\)"),
                                   ("group/g", "lists", "group/g: no complete choose run there"),
                                   ("choose/other-model", "lists", "was made with 'qwen2.5-72b', this run names 'qwen3-32b'"),
                                   ("choose/c", "names", "asks the question 'lists', the names question is read here"),
                                   ("choose/share", "lists", "asked a share of the papers only \\(paper_fraction 0.1\\)")):
        with pytest.raises(UpstreamError, match=message):
            _load({**SPEC, "choose_run": run}, question)


def _twice(rows):
    return [*rows, {**rows[1], "generated_text": "1"}]                  # p1's order 1 a second time


@pytest.mark.parametrize("change, message", [
    ({"rows": lambda rows: rows[1:]}, "paper p1 has the orders \\[1\\] with the shifts \\[1\\]; a question of 2 options has the shifts \\[0, 1\\]"),
    ({"rows": _twice}, "paper p1 has the orders \\[0, 1, 1\\]"),
    ({"rows": lambda rows: [{**r, "order": 0} for r in rows]}, "paper p1 has the orders \\[0, 0\\]"),
    ({"rows": lambda rows: [{**rows[0], "shown": [0, 2]}, *rows[1:]]}, "paper p1 has the orders \\[0, 1\\] .* over the same options"),
    ({"rows": lambda rows: [{**rows[0], "n_options": 3}, *rows[1:]]}, "paper p1, order 0: n_options 3, shown 2 ids"),
    ({"rows": lambda rows: [{**rows[0], "shown": [1, 1]}, *rows[1:]]}, "paper p1, order 0: n_options 2, shown 2 ids \\(1 different\\)"),
    ({"rows": lambda rows: [*rows, {**rows[0], "paper_id": "p9"}]}, "paper p9 is not in the paper table"),
    ({"written": 11}, "differ \\(card, here\\): \\{'rows written': \\(11, 10\\)\\}"),
    ({"written": 0, "rows": lambda rows: []}, "differ \\(card, here\\): .*'n_papers_asked': \\(5, 0\\)"),
    ({"settings": {"n_papers_asked": 6}}, "'n_papers_asked': \\(6, 5\\)"),
    ({"settings": {"n_papers": 9108}}, "'n_papers': \\(9108, 6\\)"),
    ({"settings": {"n_orders": None}}, "its card names no n_orders"),
    ({"n_orders": 1, "replies": {pid: ["1"] for pid in ASKED}, "settings": {"n_orders": 2}}, "paper p1 has the orders \\[0\\] with the shifts \\[0\\]"),
])
def test_rows_and_counts_that_do_not_fit_are_refused(gensel, change, message):
    """A missing order, a duplicate order, orders over other options, a row whose n_options is not its shown ids, a
    row of a paper the table lacks, and a card whose counts are not what is read."""
    gensel.choose("c", gensel.group("g"), "lists", change.pop("replies", ASKED), **change)
    with pytest.raises(UpstreamError, match=message):
        _load()


def test_the_papers_file_must_be_the_one_the_run_read(gensel, starts):
    """analysis's own copy of the papers file the choose card names: a copy with another sha256, papers with other true
    authors than the table, a paper the table lacks, a table paper lacking in the file, and no copy at all."""
    group = gensel.group("g")
    gensel.choose("c", group, "lists", ASKED)
    _load()
    gensel.choose("other", group, "lists", ASKED, settings={"papers_sha256": "f" * 64})
    with pytest.raises(UpstreamError, match="read a papers file with the sha256 ffffffff, analysis's papers_9108.csv has"):
        _load({**SPEC, "choose_run": "choose/other"})
    gensel.choose("elsewhere", group, "lists", ASKED, settings={"papers_file": "gen_select/data/inputs/papers_none.csv"})
    with pytest.raises(ConfigError, match="read gen_select/data/inputs/papers_none.csv; analysis has no copy of it"):
        _load({**SPEC, "choose_run": "choose/elsewhere"})
    for n, (papers, message) in enumerate((
            ([(p[0], *p[1:5], ["Someone Else"], *p[6:]) if p[0] == "p3" else p for p in PAPERS], "1 paper\\(s\\) have other true authors than the paper table \\(the first: p3\\)"),
            ([*PAPERS, ("p7", *PAPERS[0][1:])], "1 paper\\(s\\) are not in the paper table \\(the first: p7\\)"),
            (PAPERS[:4], "2 paper\\(s\\) of the paper table are not in it \\(the first: p5\\)"))):
        write_papers(gensel.papers, papers)
        gensel.choose(f"p{n}", group, "lists", ASKED)                      # its card names the sha256 of the file as it is now
        with pytest.raises(UpstreamError, match=message):
            _load({**SPEC, "choose_run": f"choose/p{n}"})


def test_a_group_run_that_does_not_fit_is_refused_and_never_fetched(gensel, monkeypatch):
    """The group run of the choose card: not complete, of another model, not ranked by the choose run's rule, another
    file than the one the choose run read (sha256), not listed among the card's inputs, and a file that is not here:
    refused with the command that fetches it, and no process is started to fetch it."""
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("a missing group file must not be fetched"))
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a missing group file must not be fetched"))
    for name, change, message in (
            ("started", {"status": "started"}, "group/started: no complete group run there"),
            ("model", {"model": "qwen2.5-72b"}, "group/model was made with 'qwen2.5-72b', this run names 'qwen3-32b'"),
            ("unranked", {"rankings": ["probability"]}, "group/unranked has rankings \\['probability'\\], not the rule 'total_probability'"),
            ("cardonly", {"file": False}, "group/cardonly: its groups.jsonl is not here \\(nothing is fetched by this analysis\\); fetch it first: "
                                          "python core/scripts/fetch.py --experiment gen_select --runs group/cardonly")):
        gensel.choose(name, gensel.group(name, **change), "lists", ASKED)
        with pytest.raises(UpstreamError, match=message):
            _load({**SPEC, "choose_run": f"choose/{name}"})
    group = gensel.group("g")
    gensel.choose("sha", group, "lists", ASKED, group_sha="e" * 64)
    with pytest.raises(UpstreamError, match="group/g/groups.jsonl.gz here has the sha256 .*, choose/sha read one with eeeeeeee"):
        _load({**SPEC, "choose_run": "choose/sha"})
    gensel.choose("unlisted", gensel.group("h"), "lists", ASKED)
    card = gensel.runs / "choose" / "unlisted" / "run.json"
    card.write_text(json.dumps({**json.loads(card.read_text()), "inputs": []}), encoding="utf-8")
    with pytest.raises(UpstreamError, match="choose/unlisted: its card does not list group/h/groups.jsonl.gz among its inputs"):
        _load({**SPEC, "choose_run": "choose/unlisted"})
    gensel.choose("nogroup", "group/nowhere", "lists", ASKED)
    with pytest.raises(UpstreamError, match="group/nowhere: no complete group run there"):
        _load({**SPEC, "choose_run": "choose/nogroup"})


@pytest.mark.parametrize("lines, replies, message", [
    (lambda ls: ls[:-1], ASKED, "group/g: 1 paper\\(s\\) of the paper table have no line \\(the first: p6\\)"),
    (lambda ls: [*ls, ls[0]], ASKED, "group/g: paper p1 is there twice"),
    (lambda ls: [*ls, {**ls[0], "paper_id": "p9"}], ASKED, "group/g: paper p9 is not in the paper table"),
    (lambda ls: [{**ls[0], "ranks": {"total_probability": [2, 1, 0]}}, *ls[1:]], ASKED,
     "paper p1: its question shows the options \\[0, 1\\]... \\(2\\), its line of group/g gives \\[1, 2\\]... \\(2\\)"),
    (lambda ls: [{**ls[0], "ranks": {"total_probability": [0]}}, *ls[1:]], ASKED,
     "paper p1: its question shows the options \\[0, 1\\]... \\(2\\), its line of group/g gives \\[0\\]... \\(1\\)"),
    (lambda ls: ls, {k: v for k, v in ASKED.items() if k != "p5"}, "paper p5 has 2 options in group/g \\(a question is asked from 2\\) and no row in choose/c"),
    (lambda ls: [{**ls[0], "lists": [{**ls[0]["lists"][0], "people": [0]}, *ls[0]["lists"][1:]]}, *ls[1:]], ASKED,
     "paper p1, group/g: list 0: its shown_text gives 2 names, the list has 1 people"),
])
def test_a_group_file_that_does_not_fit_the_rows_is_refused(gensel, lines, replies, message):
    """A table paper without a line, a line twice, a line of an unknown paper, a question over other options than the
    line's top options (an id the line does not rank among them; fewer options), a paper with two lists and no row,
    and a list gen-select's own code cannot read (the refusal names the paper)."""
    group = gensel.group("g", lines=lines([group_line(pid, ls) for pid, ls in LISTS.items()]))
    gensel.choose("c", group, "lists", replies)
    rows = _load()
    with pytest.raises(UpstreamError, match=message):
        answers_by_paper(rows, lambda questions, names: [])


def test_the_group_file_is_read_as_a_stream(gensel, monkeypatch):
    """One line at a time: when the reader of the second paper runs, the third line has not been parsed yet."""
    import gen_select.group.results as group_results
    gensel.choose("c", gensel.group("g"), "lists", ASKED)
    parsed, real = [], group_results.iter_jsonl_resume

    def counting(p):
        for line in real(p):
            parsed.append(line["paper_id"])
            yield line
    monkeypatch.setattr(group_results, "iter_jsonl_resume", counting)
    at_read = []
    answers_by_paper(_load(), lambda questions, names: at_read.append(len(parsed)) or [])
    assert at_read == [1, 2, 3, 4, 5, 6] and parsed == IDS
    with gzip.open(gensel.runs / "group" / "g" / "groups.jsonl.gz", "rt") as f:
        assert len(f.readlines()) == 6


def test_gen_select_is_imported_only_when_a_gen_select_run_is_named():
    """gen-select's results modules import the model library; the score pipeline with its sources registered must not
    (a score run of the forced-starts questions runs where there is none)."""
    code = ("import sys, analysis.score.pipeline, analysis.score.rows.gen_select_rows; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'gen_select', 'torch', 'transformers'}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"

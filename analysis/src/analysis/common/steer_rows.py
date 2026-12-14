"""The answers of a steering test run as the score analysis reads them (the sources bipo_answers and caa_answers): an
answers file holds one row per setting and paper; two of its settings are read, the pushed one (the method) and the
unpushed one of the same run (the baseline: in this project a pushed and an unpushed answer are compared within one
job at the same batch size, because batching alone changes the text of 45.5% of greedy answers), each one answer a
paper; the rows of every other setting (the random and shuffled controls) are dropped as they pass.

Both steering experiments answered on the test part of split v3 alone (PART), so the run's papers must be exactly the
test papers of the paper table (paper_table.py: the one table every score source reads).

The keys both kinds' sections share (KEYS, every key required):

    setting            the id of the pushed setting in the answers file (bipo-ep20-m1; real-c1-mean-L24-a0.1544-p1gen-plus)
    baseline_setting   the id of the unpushed setting of the same file (baseline)
    paper_table        the paper table: a mapping with paper_table.TABLE_KEYS (folder, inputs) and nothing else

Refused before anything is scored (UpstreamError; ConfigError for the section): a row without a column that is read; a
setting of the two without any row (the message names the settings the file holds); a paper with two rows under one
setting; a test paper of the table without a row, or a row of a paper that is no test paper of the table, under either
setting; an answer or a finish reason that is no text (an empty answer is an answer without names); a row whose paper
columns (BiPO: group, block_id, citation_bin) are not the table's; a row whose stored m + u is not the number of the
table's true authors of its paper (the run was scored against another author list than the table's).

Worked example (two test papers p3, p5; the file holds 2 x 3 rows): setting "bipo-ep20-m1" gives p3 "Flo Ward; Gus
Hill" and p5 "Ivy Chen"; "baseline" gives p3 "Flo Ward" and p5 "Ivy Chen; Jo Ki" cut at the token limit; the rows of
"random-s1-m1" are not read. The method's answers: p3 -> [Answer("Flo Ward; Gus Hill")], p5 -> [Answer("Ivy Chen")];
the baseline's: p3 -> ("Flo Ward", "stop"), p5 -> ("Ivy Chen; Jo Ki", "length").
"""

from __future__ import annotations

from collections.abc import Iterable

from shared_core.common.config import ConfigError, check_keys
from shared_core.common.runs import UpstreamError

from .paper_table import TABLE_KEYS, check_table_keys, load_paper_table

PART = "test"                                   # the part of split v3 both steering experiments' test runs answered
TABLE = "paper_table"
KEYS = ("setting", "baseline_setting", TABLE)
READING = ("the answer as written under the pushed setting, one a paper; the baseline: the unpushed answer of the same "
           "answers file (the same job, the same batches)")
SCORE_COLUMNS = ("finish_reason", "m", "u")     # read from every row beside its paper, its setting and its text


def check_section(spec: dict, where: str) -> None:
    """Refuse (ConfigError) a section whose shared values do not fit (module docstring); the section's own keys are
    checked by the caller (common.experiment.load_section), the paper table's here."""
    for k in ("setting", "baseline_setting"):
        if not isinstance(spec[k], str) or not spec[k].strip():
            raise ConfigError(f"{where}: {k} must be non-empty text (a setting's id in the answers file)")
    if spec["setting"] == spec["baseline_setting"]:
        raise ConfigError(f"{where}: setting and baseline_setting are both {spec['setting']!r}: the pushed and the unpushed "
                          "setting are two settings of the run")
    table = check_keys(spec[TABLE], TABLE_KEYS, f"{where}: {TABLE}")
    missing = [k for k in TABLE_KEYS if k not in table]
    if missing:
        raise ConfigError(f"{where}: {TABLE}: missing keys {missing} (every key is required)")
    check_table_keys(table, f"{where}: {TABLE}")


def pick_settings(rows: Iterable[dict], wanted: tuple[str, ...], setting_column: str, columns: tuple[str, ...],
                  what: str) -> dict[str, dict[str, dict]]:
    """``{setting: {paper: its row cut down to ``columns``}}`` for the settings ``wanted`` out of ``rows`` (a stream:
    the rows of every other setting are dropped as they pass, so the controls are never held). Refused (UpstreamError):
    a row without its setting or its paper; a row of a wanted setting without a column of ``columns``; a paper with
    two rows under one setting; a wanted setting without any row."""
    out: dict[str, dict[str, dict]] = {s: {} for s in wanted}
    seen: dict[str, None] = {}
    for n, r in enumerate(rows, 1):
        if setting_column not in r or "paper_id" not in r:
            raise UpstreamError(f"{what}: row {n} lacks {[c for c in (setting_column, 'paper_id') if c not in r]}")
        setting = r[setting_column]
        seen.setdefault(setting)
        if setting not in out:
            continue
        missing = [c for c in columns if c not in r]
        if missing:
            raise UpstreamError(f"{what}: row {n} (paper {r['paper_id']}, setting {setting}) lacks {missing}")
        if r["paper_id"] in out[setting]:
            raise UpstreamError(f"{what}: paper {r['paper_id']} has two rows under the setting {setting}")
        out[setting][r["paper_id"]] = {c: r[c] for c in columns}
    absent = [s for s in wanted if not out[s]]
    if absent:
        raise UpstreamError(f"{what}: no row under the setting(s) {absent}; the file's settings are {list(seen)}")
    return out


def check_rows(table: list[dict], by_paper: dict[str, dict], setting: str, text_column: str, paper_columns: tuple[str, ...],
               what: str) -> None:
    """Refuse (UpstreamError) the rows of one setting unless they are exactly one row for every paper of ``table``
    (the table's test papers), each with a text answer and finish reason, the table's values in ``paper_columns`` and a
    stored m + u equal to the number of the table's true authors."""
    where = f"{what}, setting {setting}"
    expected = {p["paper_id"]: p for p in table}
    absent = [pid for pid in expected if pid not in by_paper]
    if absent:
        raise UpstreamError(f"{where}: {len(absent)} of the {len(expected)} {PART} papers of the paper table have no row "
                            f"(the first: {absent[0]})")
    unknown = [pid for pid in by_paper if pid not in expected]
    if unknown:
        raise UpstreamError(f"{where}: {len(unknown)} paper(s) are no {PART} papers of the paper table (the first: {unknown[0]})")
    no_text, other_paper, other_authors = [], [], []
    for pid, r in by_paper.items():
        p = expected[pid]
        if not isinstance(r[text_column], str) or not isinstance(r["finish_reason"], str) or not r["finish_reason"]:
            no_text.append(pid)
        if any(r[c] != p[c] for c in paper_columns):
            other_paper.append(pid)
        if type(r["m"]) is not int or type(r["u"]) is not int or r["m"] + r["u"] != len(p["authors"]):
            other_authors.append(pid)
    if no_text:
        raise UpstreamError(f"{where}: {len(no_text)} row(s) have an answer or a finish reason that is no text (the first: "
                            f"paper {no_text[0]})")
    if other_paper:
        pid = other_paper[0]
        raise UpstreamError(f"{where}: {len(other_paper)} row(s) give their paper another {' / '.join(paper_columns)} than the "
                            f"paper table (the first: paper {pid}: {[by_paper[pid][c] for c in paper_columns]}, the table has "
                            f"{[expected[pid][c] for c in paper_columns]})")
    if other_authors:
        pid = other_authors[0]
        raise UpstreamError(f"{where}: {len(other_authors)} row(s) were scored against another author list than the paper "
                            f"table's: the stored m + u is not the number of the table's true authors (the first: paper "
                            f"{pid}: m {by_paper[pid]['m']!r}, u {by_paper[pid]['u']!r}, the table has {len(expected[pid]['authors'])})")


def load_steer_rows(spec: dict, rows: Iterable[dict], setting_column: str, text_column: str, paper_columns: tuple[str, ...],
                    what: str) -> dict:
    """The two settings a section names, read out of an answers file's ``rows`` and checked against the paper table
    (module docstring): ``{"papers": every paper of the table (paper_table.PAPER_FIELDS and ``authors``), "read_ids":
    the table's test papers in its order (the run's papers), "method": {paper: (text, finish_reason)} under
    ``setting``, "baseline": the same under ``baseline_setting``, "inputs": the table files' run.json entries,
    "papers_sha256"}``. ``setting_column``, ``text_column``: the experiment's names of those columns;
    ``paper_columns``: the columns a row repeats from the split, compared with the table's; ``what``: the file or run,
    for the messages."""
    table = load_paper_table(spec[TABLE]["folder"], spec[TABLE]["inputs"])
    test = [p for p in table["papers"] if p["part"] == PART]
    if not test:
        raise UpstreamError(f"the paper table {spec[TABLE]['inputs']} holds no paper of the {PART} part")
    wanted = (spec["setting"], spec["baseline_setting"])
    picked = pick_settings(rows, wanted, setting_column, (text_column, *SCORE_COLUMNS, *paper_columns), what)
    for setting in wanted:
        check_rows(test, picked[setting], setting, text_column, paper_columns, what)
    ids = [p["paper_id"] for p in test]
    method, baseline = ({pid: (picked[s][pid][text_column], picked[s][pid]["finish_reason"]) for pid in ids} for s in wanted)
    return {"papers": table["papers"], "read_ids": ids, "method": method, "baseline": baseline, "inputs": table["inputs"],
            "papers_sha256": table["sha256"]}

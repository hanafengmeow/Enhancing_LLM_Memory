"""Hand-written runs of gen-select for the score tests (the ``gensel`` fixture of conftest.py), beside the hand-written
starts_choice/ of starts_runs.py whose input file is the paper table: a group run (each paper's lists and people), a
choose run of the list question or of the names question about it, and analysis's copy of the papers file the choose
run read, each with the run.json its reader checks. No model runs.

A group run is written from ``{paper: [the names of list 0, of list 1, ...]}``: a list's shown text is its names joined
by "; ", the people are the distinct names in the order first written, and every ranking rule orders the lists and the
people by their id. A choose run shows the top ``options`` of them in that order (no seeded shuffle) and rotates it by
the question's shifts (shared_core numbered.shifts): with two options and two orders, order 0 shows them as ranked and
order 1 the other way round."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

from shared_core.authorship.questions.numbered import rotated, shifts
from shared_core.common.files import sha256_file
from starts_runs import PAPERS

FOLDER = "gen_select"
PAPERS_FILE = "papers_9108.csv"
LIST_RULE, PEOPLE_RULE = "total_probability", "answer_count"
PAPER_TABLE = {"folder": "starts_choice", "inputs": ["papers_all.jsonl"]}
# The lists of the six papers' sampled answers (p4 wrote one list; p2's second list ends in a full stop, shown without).
LISTS = {"p1": [["Zed Nobody", "Ann Lee"], ["Ann Lee", "Bo Park"], ["Cy Diaz"]], "p2": [["Max Other"], ["Eve Stone."]],
         "p3": [["Flo Ward", "Gus Hill"], ["Ned Stray"]], "p4": [["Pat Guess"]], "p5": [["Ivy Chen", "Jo Kim"], ["Ivy Chen"]],
         "p6": [["Lou Reed"], ["Kay Moss"]]}


def write_papers(file: Path, papers=PAPERS) -> None:
    """A papers file (the columns of papers_9108.csv) of the papers of starts_runs.py."""
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paper_id", "title", "year", "field", "citations", "citation_bin", "n_authors", "authors_json"])
        for pid, citation_bin, _, _, _, authors, *_ in papers:
            w.writerow([pid, f"Title of {pid}", 2000, "mathematics", 1, citation_bin, len(authors), json.dumps(authors)])


def group_line(pid: str, lists: list[list[str]]) -> dict:
    """The group line of a paper whose answers wrote ``lists`` (module docstring)."""
    people = list(dict.fromkeys(n for names in lists for n in names))
    return {"paper_id": pid, "k": len(lists), "no_name_samples": [],
            "lists": [{"list_id": i, "people": sorted(people.index(n) for n in names), "samples": [i], "n_answers": 1, "first_sample": i,
                       "shown_text": "; ".join(names), "name_frequency": 0.5, "mean_logp": -1.0, "total_logp": -2.0}
                      for i, names in enumerate(lists)],
            "people": [{"person": i, "name": n, "spellings": {n: [0]}, "n_answers": 1, "total_logp": -2.0} for i, n in enumerate(people)],
            "ranks": {LIST_RULE: list(range(len(lists)))}, "people_ranks": {PEOPLE_RULE: list(range(len(people)))}}


class GenSelect:
    def __init__(self, root: Path):
        self.root = root                                     # holds analysis/, starts_choice/ and gen_select/
        self.runs = root / FOLDER / "data" / "runs"
        self.papers = root / "analysis" / "data" / "inputs" / PAPERS_FILE
        write_papers(self.papers)

    def _run(self, step: str, name: str, card: dict, file: str, rows: list[dict] | None) -> str:
        d = self.runs / step / name
        d.mkdir(parents=True)
        if rows is not None:
            with gzip.open(d / file, "wt", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        (d / "run.json").write_text(json.dumps({"run_id": name, "status": "complete", **card}), encoding="utf-8")
        return f"{step}/{name}"

    def group(self, name: str, lists: dict[str, list[list[str]]] = LISTS, model="qwen3-32b", status="complete", lines=None,
              rankings=(LIST_RULE,), people_rankings=(PEOPLE_RULE,), file=True) -> str:
        """A group run. ``lines``: its lines as written (default: ``group_line`` of every paper of ``lists``);
        ``file`` False: the card alone, as a clone holds a run whose file lives on Hugging Face."""
        rows = [group_line(pid, ls) for pid, ls in lists.items()] if lines is None else lines
        card = {"status": status, "settings": {"model": model, "rankings": list(rankings), "people_rankings": list(people_rankings)}}
        return self._run("group", name, card, "groups.jsonl.gz", rows if file else None)

    def choose(self, name: str, group: str, question: str, replies: dict[str, list], options=2, n_orders=2, model="qwen3-32b",
               status="complete", lists: dict[str, list[list[str]]] = LISTS, rows=None, group_sha=None, settings=None, written=None) -> str:
        """A choose run about the group run ``group``. ``replies``: {paper: [the reply of each order: text, or (text,
        finish reason)]}; a paper without an entry was not asked. ``lists``: what the group run was written from (the
        options shown: the top ``options`` lists, or people, by id). ``rows``: a function that changes the rows
        before they are written; ``settings``, ``written``, ``group_sha``: what the card says instead of the truth."""
        out = []
        for pid, texts in replies.items():
            line = group_line(pid, lists[pid])
            ids = (line["ranks"][LIST_RULE] if question == "lists" else line["people_ranks"][PEOPLE_RULE])[:options]
            for order, (shift, reply) in enumerate(zip(shifts(len(ids), n_orders), texts, strict=True)):
                text, finish = reply if isinstance(reply, tuple) else (reply, "stop")
                out.append({"paper_id": pid, "order": order, "shift": shift, "batch_index": 0, "shown": rotated(ids, shift),
                            "n_options": len(ids), "generated_text": text, "finish_reason": finish, "n_tokens": 3})
        out = rows(out) if rows else out
        group_file = self.runs / group / "groups.jsonl.gz"
        card = {"status": status,
                "settings": {"model": model, "group_run": group, "question": question, "options": options,
                             "rule": LIST_RULE if question == "lists" else PEOPLE_RULE, "paper_fraction": None, "seed": 42,
                             "n_orders": n_orders, "papers_file": f"{FOLDER}/data/inputs/{PAPERS_FILE}",
                             "papers_sha256": sha256_file(self.papers), "n_papers": len(PAPERS), "n_papers_asked": len(replies),
                             **(settings or {})},
                "inputs": [{"file": f"{FOLDER}/data/inputs/{PAPERS_FILE}", "sha256": sha256_file(self.papers)},
                           {"file": f"{FOLDER}/data/runs/{group}/groups.jsonl.gz",
                            "sha256": group_sha or (sha256_file(group_file) if group_file.exists() else "0" * 64)}],
                "written": {"choose": len(out) if written is None else written}, "upstream_runs": [group]}
        return self._run("choose", name, card, "choices.jsonl.gz", out)

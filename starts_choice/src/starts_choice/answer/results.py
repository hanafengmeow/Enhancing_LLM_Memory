"""What an answer run writes and how it is read back: the names, the files, every column with its meaning, the loaders
of one run and of a set of shard runs, and the run's README.

    data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/candidates.jsonl.gz   one row per paper and candidate of the pool
    data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/lists.jsonl.gz        one row per paper, menu and distinct list
    data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/questions.jsonl.gz    one row per question asked (menu x order)

A run holds one pool (``starts`` or ``ordinary``). A sharded run is ``n`` runs of their own, each complete by itself
(tag ``<tag>-s<i>of<n>``); nothing merges them: ``load_shards`` reads them as one after checking them against each
other and against the input's papers.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.questions.numbered import shifts
from shared_core.common.config import runs_dir
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import COMPLETE, UpstreamError, model_slug, read_run_card, resolve_run, run_ref
from shared_core.common.shards import take_shard

from .choice import MIN_ASKED
from .cohort import read_all, read_papers

STEP = "answer"
ORDINARY, STARTS = "ordinary", "starts"            # the comparator pool and the method's pool
ARMS = (ORDINARY, STARTS)
CANDIDATES_FILE, LISTS_FILE, QUESTIONS_FILE = "candidates.jsonl", "lists.jsonl", "questions.jsonl"
PER_SHARD = ("shard", "n_papers")                    # the settings that differ between the shards of one run
READ_OUT = ("{digits: the log p of the tokens 0..9 in that order; end: the log p of the end-of-turn token; top: the 5 "
            "most likely tokens, {token_id, text, logp}}")

CANDIDATE_COLUMNS = {
    "paper_id": "the paper",
    "pool": "the pool: starts (the method) or ordinary (the comparator)",
    "candidate": "the candidate's place in its pool, from 0 (starts: the start's place by probability; candidate 0 is the model's greedy answer when its start has rank 1, that is unless the most likely token is white space or a stop token; ordinary: the sample index)",
    "text": "the candidate answer (starts: the forced first token and its greedy continuation; ordinary: the stored sample as generated)",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "prompt_tokens": "tokens of the prompt this candidate was generated from (starts: the question and the forced token)",
    "new_tokens": "tokens generated for it, the end-of-turn token counted when the answer stopped by itself (starts: the forced token counted)",
    "start": "starts only: the forced first token {token_id, text, logp, rank} (logp: its log probability after the question; rank: its place in the whole vocabulary, 1 = the most likely); null for ordinary",
    "sample_index": "ordinary only: the stored sample's index in gen-select's sample run; null for starts",
    "token_ids": "starts only: the token ids the text is decoded from, the forced token first, then the generated ones up to the end-of-turn token (not included); null for ordinary (the stored samples hold no ids)",
    "overhead_tokens": "tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0)",
    "forward_sum": "log p(the text + the end-of-turn token | the open question), summed over tokens",
    "forward_mean": "the same per token",
    "score_tokens": "tokens of that scoring pass: the question, the text and the end-of-turn token",
    "token_logps": "the log p of every scored token in order: the text's tokens, then the end-of-turn token (forward_sum is their sum)",
}
LIST_COLUMNS = {
    "paper_id": "the paper",
    "pool": "the pool",
    "k": "the menu: the pool's first k candidates (one of the experiment's menus)",
    "list_id": "the list's place among the menu's distinct lists, in the order first written, from 0",
    "people": "the list's people, sorted: the people of the menu's candidates numbered in the order first written (shared_core.authorship.people); the same number twice = one person named twice",
    "members": "the candidates that wrote this list (their places in the pool): the same people, name order and spelling ignored",
    "shown": "the candidate the list is shown as: its most often written answer that stopped by itself (a tie: the earliest); when all were cut, the earliest",
    "shown_text": "that candidate's text, or, when all were cut, the earliest candidate's names joined by '; '",
    "option": "the text a question shows for this list: the names of the shown answer on one line, joined by ', '",
}
QUESTION_COLUMNS = {
    "paper_id": "the paper",
    "pool": "the pool",
    "k": "the menu the question is about",
    "order": "which of the menu's orders this is, from 0",
    "shift": "the rotation of the menu's seeded base order: number i + 1 shows the base order's option (i + shift) mod n",
    "shown": "the list ids at the numbers 1..n: shown[x - 1] is the list_id behind number x",
    "n_options": "n, the lists shown",
    "generated_text": "the model's answer as written (greedy), special tokens left out; not parsed",
    "finish_reason": "stop (the model ended the answer) or length (cut at answer_max_new_tokens)",
    "n_tokens": "tokens of the written answer, up to the end-of-turn token (not counted)",
    "token_ids": "the token ids of the written answer",
    "prompt_tokens": "tokens of the question's prompt",
    "first": f"the read-out of the answer's first position {READ_OUT}",
    "second": "per digit d that begins a two-digit number of the menu (key 'd', 10 * d <= n): the same read-out of the position after the prompt followed by d; empty for a menu of at most 9 lists",
}


def pool_label(arm: str, k: int) -> str:
    """``starts@8``: the name of a menu, a pool's first k candidates."""
    return f"{arm}@{k}"


def shard_tag(tag: str, shard: tuple[int, int] | None) -> str:
    """The run tag of shard i of n, ``<tag>-s<i>of<n>``; the tag itself without a shard. Not
    shared_core.common.shards.shard_tag: that one gives ``<tag>.shard<i>of<n>``, the name of a part of a run that must be
    merged (upstream.check_upstream refuses it); a shard here is a complete run of its own that nothing merges."""
    return tag if shard is None else f"{tag}-s{shard[0]}of{shard[1]}"


def load_input(file: str | Path, part: str | None = None) -> list[dict]:
    """One input file's rows, gold part included (cohort.read_papers): the evaluate step's reader."""
    return read_papers(file, part)


def load_inputs(files: list[str | Path]) -> list[dict]:
    """The rows of a run's input files, in the order a run reads them (cohort.read_all), gold part included."""
    return read_all(files)


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete answer run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def load_run(ref: str | Path) -> dict:
    """A complete run's rows by paper: ``{"card", "candidates": {paper: [rows]}, "lists": {paper: {k: [rows]}},
    "questions": {paper: {k: [rows, by order]}}}``. Refused (UpstreamError): a missing file; a candidate, list or
    question out of order; a row of another pool than the run's; and rows that do not fit each other (``check_run``)."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    pool = card["settings"]["pool"]
    out = {"card": card, "candidates": {}, "lists": {}, "questions": {}}
    for name in (CANDIDATES_FILE, LISTS_FILE, QUESTIONS_FILE):
        if not (d / name).exists() and not (d / (name + ".gz")).exists():
            raise UpstreamError(f"{run_ref(d)}: the complete run has no {name}.gz here; fetch it: "
                                f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    for name, part, place in ((CANDIDATES_FILE, "candidates", "candidate"), (LISTS_FILE, "lists", "list_id"),
                              (QUESTIONS_FILE, "questions", "order")):
        for r in iter_jsonl_resume(d / name):
            if r["pool"] != pool:
                raise UpstreamError(f"{run_ref(d)}: a row of pool {r['pool']!r} in a run of pool {pool!r}")
            rows = out[part].setdefault(r["paper_id"], [] if part == "candidates" else {})
            if part != "candidates":
                rows = rows.setdefault(r["k"], [])
            if r[place] != len(rows):
                raise UpstreamError(f"{run_ref(d)}: {place} {r[place]} of paper {r['paper_id']} is out of order in {name}")
            rows.append(r)
    check_run(run_ref(d), out)
    return out


def check_run(ref: str, run: dict) -> None:
    """Refuses (UpstreamError) a run whose rows do not fit each other: another number of rows in a file than run.json
    recorded (``written``); a list or question of a paper without candidates, or of a menu the settings do not name; a
    list naming a candidate outside its menu; a menu's questions that are not exactly the orders of its lists (none
    for fewer than two lists; else one per distinct rotation, each showing every list of the menu once)."""
    settings, written = run["card"]["settings"], run["card"].get("written") or {}
    counts = {"candidates": sum(len(v) for v in run["candidates"].values()),
              "lists": sum(len(rows) for v in run["lists"].values() for rows in v.values()),
              "questions": sum(len(rows) for v in run["questions"].values() for rows in v.values())}
    for part, n in counts.items():
        if written.get(part) != n:
            raise UpstreamError(f"{ref}: {n} {part} rows, run.json recorded {written.get(part)}")
    for part in ("lists", "questions"):
        for pid, menus in run[part].items():
            if pid not in run["candidates"] or set(menus) - set(settings["menus"]):
                raise UpstreamError(f"{ref}: {part} of paper {pid} without its candidates, or of a menu other than {settings['menus']}")
    for pid in run["candidates"]:
        for k in settings["menus"]:
            lists = run["lists"].get(pid, {}).get(k, [])
            if any(not 0 <= m < k for lst in lists for m in lst["members"]):
                raise UpstreamError(f"{ref}: a list of paper {pid}, menu {k}, names a candidate outside the menu")
            asked = run["questions"].get(pid, {}).get(k, [])
            orders = len(shifts(len(lists), settings["n_orders"])) if len(lists) >= MIN_ASKED else 0
            if len(asked) != orders or any(sorted(q["shown"]) != list(range(len(lists))) for q in asked):
                raise UpstreamError(f"{ref}: paper {pid}, menu {k}: {len(asked)} questions for {len(lists)} lists "
                                    f"({orders} expected, each showing every list once)")


def shard_runs(tag: str, n_shards: int, model: str) -> tuple[list[Path], list[str]]:
    """``(the one complete run of each shard, the references of the incomplete runs beside them)`` for the runs tagged
    ``<tag>-s<i>of<n_shards>`` (``n_shards`` 1: the unsharded run ``<tag>``) of ``model``, whatever their dates.
    UpstreamError when a shard has no run, no complete run, or two complete runs."""
    found, ignored = [], []
    folders = sorted(p for p in runs_dir(STEP).glob("*") if p.is_dir())
    for i in range(1, n_shards + 1):
        want = shard_tag(tag, None if n_shards == 1 else (i, n_shards))
        mine = [p for p in folders if p.name.split("_", 2)[1:] == [model_slug(model), want]]
        done = [p for p in mine if (read_run_card(p) or {}).get("status") == COMPLETE]
        if not mine:
            raise UpstreamError(f"shard {i} of {n_shards} is missing: no run tagged {want} under {STEP}/")
        if not done:
            raise UpstreamError(f"shard {i} of {n_shards} is incomplete: {', '.join(run_ref(p) for p in mine)}")
        if len(done) > 1:
            raise UpstreamError(f"shard {i} of {n_shards} is present twice: {', '.join(run_ref(p) for p in done)}")
        found.append(done[0])
        ignored += [run_ref(p) for p in mine if p not in done]
    return found, ignored


def load_shards(tag: str, n_shards: int, model: str, paper_ids: list[str]) -> dict:
    """The shard runs of ``tag`` read as one: ``{"runs": [references], "ignored": [incomplete runs beside them],
    "settings": the settings they share, "candidates", "lists", "questions"}`` (as ``load_run``). Refused
    (UpstreamError): a shard missing, incomplete or present twice (``shard_runs``); settings (the inputs' sha256 among
    them) that differ between the shards; a shard whose papers are not exactly its share of ``paper_ids`` (the inputs'
    papers in the order read: shard i holds papers i-1, i-1+n, ...), so every paper is there once; a paper without
    its full pool; lists and questions that do not fit the candidates or each other (``load_run``: ``check_run``)."""
    dirs, ignored = shard_runs(tag, n_shards, model)
    out = {"runs": [run_ref(d) for d in dirs], "ignored": ignored, "settings": None, "candidates": {}, "lists": {}, "questions": {}}
    for i, d in enumerate(dirs, start=1):
        run = load_run(d)
        shared = {k: v for k, v in run["card"]["settings"].items() if k not in PER_SHARD}
        if out["settings"] is None:
            out["settings"] = shared
        elif shared != out["settings"]:
            keys = sorted(k for k in set(shared) | set(out["settings"]) if shared.get(k) != out["settings"].get(k))
            raise UpstreamError(f"{run_ref(d)} and {out['runs'][0]} differ in their settings: {keys}")
        expected = take_shard(paper_ids, None if n_shards == 1 else (i, n_shards))
        if sorted(run["candidates"]) != sorted(expected):
            raise UpstreamError(f"{run_ref(d)} holds {len(run['candidates'])} papers, not exactly the {len(expected)} of "
                                f"shard {i} of {n_shards} of the input")
        for pid, cands in run["candidates"].items():
            if len(cands) != shared["n_candidates"]:
                raise UpstreamError(f"{run_ref(d)}: paper {pid} has {len(cands)} candidates, not {shared['n_candidates']}")
        for part in ("candidates", "lists", "questions"):
            out[part].update(run[part])
    return out


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and input, the three files with every column."""
    s = card.get("settings") or {}
    tables = []
    for name, columns, rows in ((CANDIDATES_FILE, CANDIDATE_COLUMNS, "one row per paper and candidate"),
                                (LISTS_FILE, LIST_COLUMNS, "one row per paper, menu and distinct list"),
                                (QUESTIONS_FILE, QUESTION_COLUMNS, "one row per question asked (paper, menu, order)")):
        tables += [f"`{name}.gz`, {rows}:", "", "| Column | Meaning |", "|---|---|",
                   *(f"| {k} | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the answer step (starts_choice/docs/designdoc.md): per paper the pool's candidate answers "
        "(starts: the most likely distinct first answer tokens, each forced and continued greedily; ordinary: the stored "
        "samples) with their forward scores, the distinct author lists of each menu (the pool's first k candidates), and "
        "one numbered question per menu and order, its answer as written with the raw read-out. Nothing is parsed, picked "
        "or scored against the true authors here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; shard: {s.get('shard')}; limit: {s.get('limit')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')})",
        f"- pool: {s.get('pool')}, {s.get('n_candidates')} candidates a paper, {s.get('max_new_tokens')} tokens an answer; "
        f"menus {s.get('menus')}; prompt {s.get('prompt')}, {s.get('n_orders')} orders, "
        f"{s.get('answer_max_new_tokens')} tokens a written answer; seed {s.get('seed')}",
        f"- people: {s.get('people_rule')}",
        f"- lists: {s.get('list_rule')}",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- written: {card.get('written')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", *tables,
    ])

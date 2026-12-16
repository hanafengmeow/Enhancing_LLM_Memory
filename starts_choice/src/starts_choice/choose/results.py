"""What a choose run writes and how it is read back: the names, the file, every column with its meaning, the loaders
of one run and of a set of shard runs, and the run's README.

    data/runs/choose/<date>_<model>_<tag>[-s<i>of<n>]/questions.jsonl.gz   one row per paper and order of its question

A sharded run is ``n`` runs of their own, each complete by itself (tag ``<tag>-s<i>of<n>``); nothing merges them:
``load_shards`` reads them as one after checking them against each other and against the input's papers.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.questions.numbered import shifts
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref
from shared_core.common.shards import take_shard

from ..common import tagged_runs

STEP = "choose"
QUESTIONS_FILE = "questions.jsonl"
# The step whose run gives a question's options -> the fewest options a paper is asked with. lists: one author list
# an option, the model writes one number, so one option leaves nothing to choose. people: one name spelling an option,
# the model writes the names it is sure of, or "none", so one name is still a question (the user, 2026-12-09).
OPTION_STEPS = {"lists": 2, "people": 1}
MIN_ASKED = OPTION_STEPS["lists"]                    # the list question's (the evaluate step reads it)
PER_SHARD = ("shard", "n_papers")                    # the settings that differ between the shards of one run
READ_OUT = ("{digits: the log p of the tokens 0..9 in that order, end: the log p of the end-of-turn token, top: the 5 "
            "most likely tokens, each {token_id, text, logp}}; raw log probabilities over the whole vocabulary, nothing "
            "renormalised")
ANSWER_COLUMNS = {                                   # every row of either question
    "paper_id": "the paper",
    "order": "which of the paper's orders this is, from 0",
    "shift": "the rotation of the paper's seeded base order: number i + 1 shows the base order's option (i + shift) mod n",
    "shown": "the options in the order the question shows them: shown[x - 1] is the option number (options.jsonl of the "
             "run that gave the options: settings.options_run) at place x: behind the number x of the numbered question "
             "(a lists run), or the x-th name of the names question's line (a people run)",
    "n_options": "n, the options shown: every option of the paper",
    "generated_text": "the model's answer as written (greedy), special tokens left out; not parsed",
    "finish_reason": "stop (the model ended the answer) or length (cut at answer_max_new_tokens)",
    "n_tokens": "tokens of the written answer, up to the end-of-turn token (not counted)",
    "token_ids": "the token ids of the written answer",
    "token_logps": "the log p of each token of token_ids at the place the model wrote it (greedy: the most likely token "
                   "there), raw over the whole vocabulary",
    "end_logp": "the log p of the end token the model wrote after the answer; null for an answer cut at "
                "answer_max_new_tokens",
    "prompt_tokens": "tokens of the question's prompt",
}
READ_OUT_COLUMNS = {                                 # the numbered question's rows only (a lists run)
    "first": f"the read-out of the answer's first position {READ_OUT}; with the run's first_words (not empty), also "
             "words: {word: the log p of the word's one token there} (the names question: none)",
    "second": "per digit d of the run's second_digits (key 'd'; leading: each digit that begins a two-digit number of the "
              "question, 10 * d <= n, none for at most 9 options; all: every digit 1..9): the same read-out of the "
              "position after the prompt followed by d. What would follow a second digit (a third digit, the end) is "
              "never read",
}
QUESTION_COLUMNS = {**ANSWER_COLUMNS, **READ_OUT_COLUMNS}        # a row of the numbered question (options of a lists run)
NAMES_QUESTION_COLUMNS = ANSWER_COLUMNS                          # a row of the names question (options of a people run)
COLUMNS = {"lists": QUESTION_COLUMNS, "people": NAMES_QUESTION_COLUMNS}      # options_step -> the columns of its rows
assert set(COLUMNS) == set(OPTION_STEPS)


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete choose run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def recorded(settings: dict) -> dict:
    """A run card's settings with today's names. A run written before 2026-12-08 asked about a lists run only and
    named it lists_tag / lists_run; it read no word at the first position (choose/2026-12-01_qwen3-32b_starts-all-v3-s*,
    _starts-first8-v3-s*). Their rows hold no token_logps and no end_logp."""
    if "lists_tag" not in settings:
        return settings
    rest = {k: v for k, v in settings.items() if k not in ("lists_tag", "lists_run")}
    return {**rest, "options_step": "lists", "options_tag": settings["lists_tag"], "options_run": settings.get("lists_run"),
            "first_words": []}


def load_run(ref: str | Path, columns: tuple[str, ...] | None = None) -> dict:
    """A complete run's questions by paper: ``{"card" (its settings with today's names: ``recorded``), "questions":
    {paper: [rows in the order of their orders]}}``. The file is read as a stream, one row at a time; with ``columns``
    a row keeps only those columns once it is checked, so a reader that needs the written answer alone never holds the
    token lists (token_ids, token_logps: up to 512 numbers each a row of the names question) of a whole run.
    Refused (UpstreamError): a missing file; a paper whose rows are not the orders 0, 1, ... of one set of options (each
    row showing every option once; as many rows as the distinct rotations of n options in the run's n_orders); another
    number of rows than run.json recorded."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    card = {**card, "settings": recorded(card["settings"])}
    if not (d / QUESTIONS_FILE).exists() and not (d / (QUESTIONS_FILE + ".gz")).exists():
        raise UpstreamError(f"{run_ref(d)}: the complete run has no {QUESTIONS_FILE}.gz here; fetch it: "
                            f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    out: dict[str, list[dict]] = {}
    first: dict[str, tuple[list, int]] = {}          # paper -> (the options of its first order, sorted; its n_options)
    for r in iter_jsonl_resume(d / QUESTIONS_FILE):
        rows = out.setdefault(r["paper_id"], [])
        if r["order"] != len(rows) or (rows and sorted(r["shown"]) != first[r["paper_id"]][0]):
            raise UpstreamError(f"{run_ref(d)}: order {r['order']} of paper {r['paper_id']} is out of order, or shows "
                                f"other options than the paper's first order, in {QUESTIONS_FILE}")
        if len(r["shown"]) != r["n_options"] or len(set(r["shown"])) != len(r["shown"]):
            raise UpstreamError(f"{run_ref(d)}: order {r['order']} of paper {r['paper_id']} does not show {r['n_options']} "
                                "different options")
        first.setdefault(r["paper_id"], (sorted(r["shown"]), r["n_options"]))
        rows.append(r if columns is None else {k: r[k] for k in columns})
    n_orders = card["settings"]["n_orders"]
    for pid, rows in out.items():
        want = len(shifts(first[pid][1], n_orders))
        if len(rows) != want:
            raise UpstreamError(f"{run_ref(d)}: paper {pid} has {len(rows)} orders, {want} are the rotations of "
                                f"{first[pid][1]} options")
    n, counted = sum(len(v) for v in out.values()), (card.get("written") or {}).get("questions")
    if n != counted:
        raise UpstreamError(f"{run_ref(d)}: {n} question rows, run.json recorded {counted}")
    return {"card": card, "questions": out}


def shard_runs(tag: str, n_shards: int, model: str, only: list[int] | None = None) -> tuple[list[Path], list[str]]:
    """The complete run of each shard of the choose runs tagged ``tag``, or of the shards ``only`` names
    (common.tagged_runs.shard_runs)."""
    return tagged_runs.shard_runs(STEP, tag, n_shards, model, only)


def load_shards(tag: str, n_shards: int, model: str, paper_ids: list[str], columns: tuple[str, ...] | None = None,
                only: list[int] | None = None) -> dict:
    """The shard runs of ``tag`` read as one: ``{"runs", "ignored", "settings": the settings they share, "questions"}``
    (as ``load_run``; ``columns``: the columns a row keeps). ``only``: the shard numbers read instead of all of
    1..n_shards (the caller names them and says so in what it writes; the questions are then those shards' papers).
    Refused (UpstreamError): a shard missing or incomplete (of two complete runs the earlier is read); settings that differ
    between the shards; a shard holding a paper that is not of its share of ``paper_ids`` (shard i: papers i-1, i-1+n,
    ...), or whose asked and not asked papers together are not its share (run.json: papers, papers_not_asked)."""
    dirs, ignored = shard_runs(tag, n_shards, model, only)
    out = {"runs": [run_ref(d) for d in dirs], "ignored": ignored, "settings": None, "questions": {}}
    for i, d in zip(range(1, n_shards + 1) if only is None else only, dirs):
        run = load_run(d, columns)
        shared = {k: v for k, v in run["card"]["settings"].items() if k not in PER_SHARD}
        if out["settings"] is None:
            out["settings"] = shared
        elif shared != out["settings"]:
            keys = sorted(k for k in set(shared) | set(out["settings"]) if shared.get(k) != out["settings"].get(k))
            raise UpstreamError(f"{run_ref(d)} and {out['runs'][0]} differ in their settings: {keys}")
        expected = take_shard(paper_ids, None if n_shards == 1 else (i, n_shards))
        written = run["card"].get("written") or {}
        if set(run["questions"]) - set(expected) or len(run["questions"]) + written.get("papers_not_asked", 0) != len(expected):
            raise UpstreamError(f"{run_ref(d)} holds {len(run['questions'])} asked papers and {written.get('papers_not_asked')} "
                                f"not asked, not exactly the {len(expected)} of shard {i} of {n_shards} of the input")
        out["questions"].update(run["questions"])
    return out


def check_questions(options_ref: str, choose: dict, options: dict[str, list[dict]], papers_sha256: list[str], ids: list[str],
                    min_asked: int = MIN_ASKED) -> None:
    """Refuse (UpstreamError) choose runs (``choose``: as ``load_shards`` returns them; the rows need ``order`` and
    ``shown``) that are not about the input files and the options run a reader has: other input files (data.md: the
    same sha256 or refuse), another options run in their settings, a question that does not show exactly the paper's
    options, or a paper of ``ids`` with enough options to be asked (``min_asked``: OPTION_STEPS of the options' step;
    the list question's by default) and no question. For a reader of these runs, before it writes anything."""
    if choose["settings"].get("papers_sha256") != papers_sha256:
        theirs = choose["settings"].get("papers_sha256") or []
        raise UpstreamError(f"the choose runs read input files with the sha256 {[s[:8] for s in theirs]}, the input files read "
                            f"here have {[s[:8] for s in papers_sha256]}")
    if choose["settings"].get("options_run") != options_ref:        # today's names (``recorded``)
        raise UpstreamError(f"the choose runs asked about {choose['settings'].get('options_run')}, the lists run read here is {options_ref}")
    for pid, rows in choose["questions"].items():
        numbers = sorted(o["option"] for o in options.get(pid, []))
        for q in rows:
            if sorted(q["shown"]) != numbers:
                raise UpstreamError(f"paper {pid}, order {q['order']}: the question shows the options {sorted(q['shown'])[:5]}..., "
                                    f"the lists run has {len(numbers)} options for it")
    unasked = [pid for pid in ids if len(options.get(pid, [])) >= min_asked and not choose["questions"].get(pid)]
    if unasked:
        raise UpstreamError(f"{len(unasked)} paper(s) have {min_asked} options or more and no question in the choose runs (the "
                            f"first: {unasked[0]}, {len(options[unasked[0]])} options)")


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and inputs, the file with every column (those of its question)."""
    s = recorded(card.get("settings") or {})
    names = s.get("options_step") == "people"
    what = ("per paper one names question over all the paper's name spellings (a people run's options), shown on one "
            "line separated by '; ' and asked in up to n_orders rotations of a seeded order; per order the names the "
            "model wrote, as written, and its tokens' log probabilities. No position is read out" if names else
            "per paper one numbered question over all the paper's options (the options run's: author lists of a lists "
            "run), asked in up to n_orders rotations of a seeded order; per order the answer as written, its tokens' log "
            "probabilities and the raw read-out of the positions a number is written at")
    read = "" if names else (f"; second position read after the {s.get('second_digits')} digits; words read at the first "
                             f"position: {s.get('first_words')}")
    return "\n".join([
        f"# {card.get('run_id')}", "",
        f"starts_choice, the choose step (starts_choice/docs/designdoc.md): {what}. Nothing is parsed, picked or scored "
        "against the true authors here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; shard: {s.get('shard')}; limit: {s.get('limit')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')})",
        f"- options: {s.get('options_run')} (a {s.get('options_step')} run); prompt {s.get('prompt')}, {s.get('n_orders')} "
        f"orders, at most {s.get('answer_max_new_tokens')} tokens a written answer{read}; seed {s.get('seed')}",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- written: {card.get('written')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{QUESTIONS_FILE}.gz`, one row per paper and order:", "", "| Column | Meaning |", "|---|---|",
        *(f"| `{k}` | {v} |" for k, v in COLUMNS[s.get("options_step") or "lists"].items()), "",
    ])

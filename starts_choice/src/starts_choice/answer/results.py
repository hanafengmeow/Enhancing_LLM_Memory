"""What an answer run writes and how it is read back (by the evaluate step): the names, the files, every column with
its meaning, the loaders of one run and of a set of shard runs, and the run's README.

    data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/candidates.jsonl.gz   one row per paper, pool and candidate
    data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/answers.jsonl.gz      one row per paper, pool and distinct answer
    data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/choices.jsonl.gz      one row per choice question asked

A sharded run is ``n`` runs of their own, each complete by itself (tag ``<tag>-s<i>of<n>``); nothing merges them:
``load_shards`` reads them as one after checking them against each other and against the input's papers.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import runs_dir
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import COMPLETE, UpstreamError, model_slug, read_run_card, resolve_run, run_ref
from shared_core.common.shards import take_shard

from .cohort import read_papers

STEP = "answer"
ORDINARY, STARTS = "ordinary", "starts"            # the comparator pool and the method's pool
ARMS = (ORDINARY, STARTS)
GREEDY = "greedy"                                    # the reference's rows of answers.jsonl (the stored greedy answer)
CHOICE = "choice"
SELECTORS = ("count", "forward_sum", "forward_mean", CHOICE)
CANDIDATES_FILE, ANSWERS_FILE, CHOICES_FILE = "candidates.jsonl", "answers.jsonl", "choices.jsonl"
PER_SHARD = ("shard", "n_papers")                    # the settings that differ between the shards of one run
CANDIDATE_KEPT = ("text", "finish_reason", "prompt_tokens", "new_tokens", "overhead_tokens")   # what load_run keeps of a candidate
ANSWER_KEPT = ("answer", "text", "finish_reason", "count", "forward_sum", "forward_mean")       # and of a distinct answer
CANDIDATE_LAST = ("token_ids",)    # keys added after the tune run: written last, so the tune run's keys keep their places

CANDIDATE_COLUMNS = {
    "paper_id": "the paper",
    "candidate": "the candidate's place in its pool, from 0 (ordinary: the sample index; starts: the start's place by probability)",
    "arm": "the pool, <arm>@<k>: ordinary or starts, cut to its first k candidates (every k of prefix_ks)",
    "text": "the candidate answer (ordinary: the stored sample as generated; starts: the forced first token and its greedy continuation)",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "prompt_tokens": "tokens of the prompt this candidate was generated from (starts: the question and the forced token)",
    "new_tokens": "tokens generated for it, the end-of-turn token counted when the answer stopped by itself (starts: the forced token counted)",
    "start": "starts only: the forced first token {token_id, text, logp, rank} (logp: its log probability after the question; rank: its place in the whole vocabulary, 1 = the most likely); null for ordinary",
    "cue": "always null (the routes study's cue arm is not part of this experiment; the key stays so a row equals the tune run's)",
    "sample_index": "ordinary only: the stored sample's index in gen-select's sample run",
    "overhead_tokens": "tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0)",
    "token_ids": "starts only: the token ids the text is decoded from, the forced token first, then the generated ones up to the end-of-turn token (not included)",
}
ANSWER_COLUMNS = {
    "paper_id": "the paper",
    "arm": "the pool (<arm>@<k>), or greedy: the stored greedy answer, the reference",
    "answer": "the distinct answer's place in its pool, in first-written order, from 0",
    "key": "which answer it is: the keys (surname_initial) of its names as an option shows them, in order; spelling variants of one list share a key",
    "text": "the text of the first candidate that wrote it",
    "finish_reason": "that candidate's finish reason",
    "count": "how many of the pool's candidates wrote it (the selector count)",
    "members": "which candidates wrote it (their places in the pool)",
    "overhead_tokens": "as in candidates.jsonl (greedy: 0)",
    "forward_sum": "log p(the text + the end-of-turn token | the open question), summed over tokens (the selector forward_sum)",
    "forward_mean": "the same per token (the selector forward_mean)",
    "tokens": "tokens of that scoring pass: the question, the text and the end-of-turn token",
    "token_logps": "the log p of every scored token in order: the text's tokens, then the end-of-turn token (forward_sum is their sum)",
}
CHOICE_COLUMNS = {
    "paper_id": "the paper",
    "arm": "the pool the question was asked about (<arm>@<k>, k one of choice_ks)",
    "answer_index": "the distinct answers shown as options, as their places in answers.jsonl: by count, then first written, at most choice_max_options, look-alike options left out",
    "probs": "per option (in answer_index order) its probability, renormalised over the shown letters and averaged over the option orders",
    "orders": "the option orders asked: per order the options (places in answer_index) in letter order A, B, ...",
    "order_choices": "per order the option whose letter the model gave most probability",
    "mass": "per order the probability mass on the shown letters",
    "prompt_tokens": "tokens of all the question's prompts",
    "tie": "true when two options tie at the top probability (the choice is then a seeded draw)",
    "chosen": "the option the selector choice returns (a place in answer_index)",
    "order_probs": "per order the raw probability of each shown letter A, B, ... (before renormalising and averaging); entry j belongs to the option orders[i][j]",
    "order_token_probs": "per order the probability of each letter token alone, keyed by its text ('A', ' A', ...), rounded to 6 significant digits",
}


def pool_label(arm: str, k: int) -> str:
    """``starts@8``: the name of a pool cut to its first k candidates (the ``arm`` column of every row)."""
    return f"{arm}@{k}"


def split_label(label: str) -> tuple[str, int]:
    arm, _, k = label.partition("@")
    return arm, int(k)


def shard_tag(tag: str, shard: tuple[int, int] | None) -> str:
    """The run tag of shard i of n, ``<tag>-s<i>of<n>``; the tag itself without a shard. Not
    shared_core.common.shards.shard_tag: that one gives ``<tag>.shard<i>of<n>``, the name of a part of a run that must be
    merged (upstream.check_upstream refuses it); a shard here is a complete run of its own that nothing merges."""
    return tag if shard is None else f"{tag}-s{shard[0]}of{shard[1]}"


def load_input(file: str | Path, part: str) -> list[dict]:
    """The step's input rows, gold part included (cohort.read_papers): the evaluate step's reader."""
    return read_papers(file, part)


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
    """A complete run's rows by paper: ``{"card", "candidates": {paper: {pool: [rows, CANDIDATE_KEPT]}}, "answers":
    {paper: {pool: [rows, ANSWER_KEPT]}} (the greedy reference under GREEDY), "choices": {paper: {pool: row}}}``. A
    missing file, a candidate or answer out of order and a second choice row of a pool are refused."""
    d = complete_run_dir(ref)
    out = {"card": read_run_card(d), "candidates": {}, "answers": {}, "choices": {}}
    for name in (CANDIDATES_FILE, ANSWERS_FILE, CHOICES_FILE):
        if not (d / name).exists() and not (d / (name + ".gz")).exists():
            raise UpstreamError(f"{run_ref(d)}: the complete run has no {name}.gz here; fetch it: "
                                f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    for c in iter_jsonl_resume(d / CANDIDATES_FILE):
        pool = out["candidates"].setdefault(c["paper_id"], {}).setdefault(c["arm"], [])
        if c["candidate"] != len(pool):
            raise UpstreamError(f"{run_ref(d)}: candidate {c['candidate']} of {c['paper_id']} {c['arm']} is out of order")
        pool.append({k: c[k] for k in CANDIDATE_KEPT})
    for a in iter_jsonl_resume(d / ANSWERS_FILE):
        pool = out["answers"].setdefault(a["paper_id"], {}).setdefault(a["arm"], [])
        if a["answer"] != len(pool):
            raise UpstreamError(f"{run_ref(d)}: answer {a['answer']} of {a['paper_id']} {a['arm']} is out of order")
        pool.append({k: a[k] for k in ANSWER_KEPT})
    for c in iter_jsonl_resume(d / CHOICES_FILE):
        if c["arm"] in out["choices"].setdefault(c["paper_id"], {}):
            raise UpstreamError(f"{run_ref(d)}: two choice rows of {c['paper_id']} {c['arm']}")
        out["choices"][c["paper_id"]][c["arm"]] = c
    return out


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
    "settings": the settings they share, "candidates", "answers", "choices"}`` (as ``load_run``). Refused
    (UpstreamError): a shard missing, incomplete or present twice (``shard_runs``); settings (the input's sha256 among
    them) that differ between the shards; a shard whose papers are not exactly its share of ``paper_ids`` (the input's
    papers in file order: shard i holds papers i-1, i-1+n, ...), so every paper is there once; a paper without every
    pool at its full size."""
    dirs, ignored = shard_runs(tag, n_shards, model)
    out = {"runs": [run_ref(d) for d in dirs], "ignored": ignored, "settings": None, "candidates": {}, "answers": {}, "choices": {}}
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
        pools = {pool_label(arm, k): k for arm in ARMS for k in shared["prefix_ks"]}
        for pid, by_pool in run["candidates"].items():
            if {p: len(c) for p, c in by_pool.items()} != pools:
                raise UpstreamError(f"{run_ref(d)}: paper {pid} does not have every pool at its size ({pools})")
        for part in ("candidates", "answers", "choices"):
            out[part].update(run[part])
    return out


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and input, the three files with every column."""
    s = card.get("settings") or {}
    tables = []
    for name, columns, rows in ((CANDIDATES_FILE, CANDIDATE_COLUMNS, "one row per paper, pool and candidate"),
                                (ANSWERS_FILE, ANSWER_COLUMNS, "one row per paper, pool and distinct answer"),
                                (CHOICES_FILE, CHOICE_COLUMNS, "one row per choice question asked")):
        tables += [f"`{name}.gz`, {rows}:", "", "| Column | Meaning |", "|---|---|",
                   *(f"| {k} | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the answer step (starts_choice/docs/designdoc.md): per paper the pools of candidate answers "
        "(starts: the most likely distinct first answer tokens, each forced and continued greedily; ordinary: the stored "
        "samples), every distinct answer's forward score and one choice question per pool of an asked size. Nothing "
        "here is scored against the true authors.", "",
        f"- status: {card.get('status')}; part: {s.get('part')}; papers: {s.get('n_papers')}; shard: {s.get('shard')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')})",
        f"- pools: {s.get('n_starts')} starts and {s.get('n_ordinary')} ordinary samples, read at {s.get('prefix_ks')}; "
        f"choice asked at {s.get('choice_ks')}; {s.get('max_new_tokens')} tokens an answer; seed {s.get('seed')}",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- written: {card.get('written')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", *tables,
    ])

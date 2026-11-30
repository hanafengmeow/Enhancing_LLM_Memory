"""What an answer run writes and how it is read back: the names, the file, every column with its meaning, the loaders
of one run and of a set of shard runs, and the run's README.

    data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/candidates.jsonl.gz   one row per paper and candidate of the pool

A run holds one pool (``starts`` or ``ordinary``). A sharded run is ``n`` runs of their own, each complete by itself
(tag ``<tag>-s<i>of<n>``); nothing merges them: ``load_shards`` reads them as one after checking them against each
other and against the input's papers.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import runs_dir
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import COMPLETE, UpstreamError, model_slug, read_run_card, resolve_run, run_ref
from shared_core.common.shards import take_shard

from .cohort import read_all, read_papers

STEP = "answer"
ORDINARY, STARTS = "ordinary", "starts"            # the comparator pool and the method's pool
ARMS = (ORDINARY, STARTS)
CANDIDATES_FILE = "candidates.jsonl"
PER_SHARD = ("shard", "n_papers")                    # the settings that differ between the shards of one run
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
    """A complete run's rows by paper: ``{"card", "candidates": {paper: [rows]}}``. Refused (UpstreamError): a missing
    file; a candidate out of order; a row of another pool than the run's; another number of rows than run.json recorded
    (``written.candidates``)."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    pool = card["settings"]["pool"]
    out = {"card": card, "candidates": {}}
    if not (d / CANDIDATES_FILE).exists() and not (d / (CANDIDATES_FILE + ".gz")).exists():
        raise UpstreamError(f"{run_ref(d)}: the complete run has no {CANDIDATES_FILE}.gz here; fetch it: "
                            f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    for r in iter_jsonl_resume(d / CANDIDATES_FILE):
        if r["pool"] != pool:
            raise UpstreamError(f"{run_ref(d)}: a row of pool {r['pool']!r} in a run of pool {pool!r}")
        rows = out["candidates"].setdefault(r["paper_id"], [])
        if r["candidate"] != len(rows):
            raise UpstreamError(f"{run_ref(d)}: candidate {r['candidate']} of paper {r['paper_id']} is out of order in "
                                f"{CANDIDATES_FILE}")
        rows.append(r)
    n, recorded = sum(len(v) for v in out["candidates"].values()), (card.get("written") or {}).get("candidates")
    if n != recorded:
        raise UpstreamError(f"{run_ref(d)}: {n} candidates rows, run.json recorded {recorded}")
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
    "settings": the settings they share, "candidates"}`` (as ``load_run``). Refused (UpstreamError): a shard missing,
    incomplete or present twice (``shard_runs``); settings (the inputs' sha256 among them) that differ between the
    shards; a shard whose papers are not exactly its share of ``paper_ids`` (the inputs' papers in the order read: shard
    i holds papers i-1, i-1+n, ...), so every paper is there once; a paper without its full pool."""
    dirs, ignored = shard_runs(tag, n_shards, model)
    out = {"runs": [run_ref(d) for d in dirs], "ignored": ignored, "settings": None, "candidates": {}}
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
        out["candidates"].update(run["candidates"])
    return out


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and input, the file with every column."""
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the answer step (starts_choice/docs/designdoc.md): per paper the pool's candidate answers "
        "(starts: the most likely distinct first answer tokens, each forced and continued greedily; ordinary: the stored "
        "samples) with their forward scores. Nothing is grouped, picked or scored against the true authors here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; shard: {s.get('shard')}; limit: {s.get('limit')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')})",
        f"- pool: {s.get('pool')}, {s.get('n_candidates')} candidates a paper, {s.get('max_new_tokens')} tokens an answer",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- written: {card.get('written')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{CANDIDATES_FILE}.gz`, one row per paper and candidate:", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in CANDIDATE_COLUMNS.items()), "",
    ])

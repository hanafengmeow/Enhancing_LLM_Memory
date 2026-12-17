"""What a recognize run writes and how it is read back: the names, the files, every column with its meaning, the loader
of a run's shards (``load_scores``), and the run's README.

    data/runs/recognize/<date>_<model>_<method>-k<K>-<version>[-smoke<N>][-s<i>of<n>]/
        papers.jsonl.gz    one row per paper of the run: its pool (the candidates in pool order; an empty pool explicit)
        binary.jsonl.gz    scheme A: one row per candidate, the raw Yes/No readout
        windows.jsonl.gz   scheme B: one row per window, the names shown and the raw reply with its parse

A sharded run is ``n`` complete runs of their own (``-s<i>of<n>``, papers i-1, i-1+n, ... of the input); nothing
merges them: ``load_scores`` reads them as one after checking them against each other.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref
from shared_core.common.tagged_runs import runs_of_tag
from shared_core.recognition import binary, comparative, grouping

from ..common.tagged_runs import shard_tag
from ..people import results as people_results

STEP = "recognize"
PAPERS_FILE, BINARY_FILE, WINDOWS_FILE = "papers.jsonl", "binary.jsonl", "windows.jsonl"
PER_SHARD = ("shard", "n_papers")                   # the settings that differ between the shards of one run
PAPER_COLUMNS = {
    "paper_id": "the paper",
    "n_candidates": "n, the candidates of its pool (people options of the bound run, one spelling each)",
    "candidate_ids": "the candidates' ids in pool order: the people run's option numbers (from 1); place i is index i",
    "texts": "the candidates' texts as shown, in pool order",
    "empty_pool": "true when the pool is a confirmed empty pool (n 0: absent from the sparse people run, counted in its "
                  "papers_by_number['0'], no option in its lists run); such a paper has no row in the other file",
}
BINARY_COLUMNS = {
    "paper_id": "the paper",
    "candidate_id": "the candidate's people option number",
    "place": "the candidate's 0-based place in its pool (papers.jsonl candidate_ids)",
    "text": "the candidate as shown in the question",
    "batch_index": "the batch the row was written in (a resumed run answers a batch cut off while written again)",
    "prompt_sha256": "sha256 of the rendered prompt's token ids (compact JSON)",
    "label_ids": "{yes, no}: each label's token ids, tokenized alone",
    "token_logps": "{yes, no}: the log p of each label token after the prompt (and the label's earlier tokens)",
    "l_yes": "L_yes, the summed log p of the whole Yes label",
    "l_no": "L_no, the summed log p of the whole No label",
    "score": "L_yes - L_no",
    "label_mass": "exp(L_yes) + exp(L_no): the probability of the two complete labels (a diagnostic, never a filter)",
    "top_tokens": "the top_k next tokens at the first answer position, each [id, text, probability]",
}
WINDOW_COLUMNS = {
    "paper_id": "the paper",
    "window": "the window's number within the paper, 0 .. n-1 (shared_core.recognition.grouping.schedule, keyed by the "
              "seed, the paper id and K)",
    "batch_index": "the batch the row was written in",
    "members": "the pool places shown, in display order (m = min(n, group_size) of them)",
    "candidate_ids": "their people option numbers, in display order",
    "shown": "their texts, in display order, joined by '; ' in the prompt",
    "prompt_sha256": "sha256 of the rendered prompt's token ids (compact JSON)",
    "prompt_tokens": "tokens of the rendered prompt",
    "budget": "the reply's token budget: the shown names joined (multi) or the longest (single), or empty_reply if "
              "longer, plus reply_margin_tokens",
    "text": "the reply as written (greedy), the stop token left out; not repaired",
    "token_ids": "the reply's token ids",
    "token_logps": "the log p of each reply token",
    "finish_reason": "stop (a turn-end or EOS token, the card's stop_ids) or length (the budget was hit: truncated)",
    "status": "the reply's parse (shared_core.recognition.schema.WINDOW_STATUSES): valid, partial, abstain, empty, "
              "truncated, mixed or invalid; only valid and partial windows vote",
    "picked": "the window positions of the exact names in the reply, once each, in reply order",
    "unmatched": "the reply's fields that match no shown name exactly",
    "repeats": "extra occurrences of an already picked name",
}
ROWS = {"binary": (BINARY_FILE, BINARY_COLUMNS), "comparative": (WINDOWS_FILE, WINDOW_COLUMNS)}
assert set(BINARY_COLUMNS) == (set(binary.ROW_COLUMNS) - {"question_id"}) | {"paper_id", "place", "batch_index"}
assert set(comparative.ROW_COLUMNS) - {"question_id"} <= set(WINDOW_COLUMNS)
SCORE_ROW = ("question_id", "candidate_id", "score", "votes")


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete recognize run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def shard_dirs(ref: str, n_shards: int | None) -> list[Path]:
    """The complete run of each shard of ``ref`` (``<step>/<date>_<model>_<tag>``, its shards tagged
    ``<tag>-s<i>of<n>`` whatever their dates), or ``[ref]`` itself when ``n_shards`` is None or 1. UpstreamError for
    a shard with no complete run (missing or incomplete) or with two (a duplicate)."""
    if not run_ref(resolve_run(ref)).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    if n_shards in (None, 1):
        return [complete_run_dir(ref)]
    _, slug, tag = Path(str(ref)).name.split("_", 2)
    out = []
    for i in range(1, n_shards + 1):
        done, other = runs_of_tag(STEP, slug, shard_tag(tag, (i, n_shards)))
        if len(done) != 1:
            raise UpstreamError(f"shard {i} of {n_shards} of {ref}: {len(done)} complete runs"
                                + (f" (not complete: {', '.join(run_ref(p) for p in other)})" if other else "")
                                + " (exactly one is needed)")
        out.append(done[0])
    return out


def _rows(d: Path, name: str) -> list[dict]:
    if not stored_path(d / name).exists():
        raise UpstreamError(f"{run_ref(d)}: no {name}(.gz) here; fetch it: python core/scripts/fetch.py "
                            f"--experiment starts_choice --runs {run_ref(d)}")
    return list(iter_jsonl_resume(d / name))


def load_scores(ref: str, n_shards: int | None = None) -> dict:
    """The scores of a recognize run read as one over its shards: ``{"card": the first shard's run.json, "runs": [shard
    references], "papers": {paper: its papers.jsonl row, in the input's order}, "rows": [{question_id (the paper),
    candidate_id, score, votes}, one per candidate of every paper, in paper then pool order]}``. A: score = L_yes - L_no,
    votes None. B: score = votes / m over the m scheduled appearances (comparative.vote_scores over the stored parse;
    invalid and abstaining windows count in the denominator), votes the count.
    Refused (UpstreamError): a shard missing, incomplete or held twice (``shard_dirs``); shards whose settings differ
    but for the shard; a paper held by two shards or a paper count other than the run's; a paper whose rows are not
    its pool's: papers.jsonl against the bound people run (settings.pool_run: its option numbers and texts in order, an
    empty pool only for a paper without options), A rows against their places (candidate id, place, text), B rows
    against the scheduled windows (grouping.schedule of n, group_size, seed, the paper and K: the members, their ids
    and names); a stale row mixed in by a resume or a swapped text is never read under another candidate's name. A
    rows file is required of every shard, empty when the shard holds empty pools only."""
    dirs = shard_dirs(ref, n_shards)
    cards = [read_run_card(d) for d in dirs]
    shared = [{k: v for k, v in c["settings"].items() if k not in PER_SHARD} for c in cards]
    if any(s != shared[0] for s in shared[1:]):
        keys = sorted({k for s in shared[1:] for k in set(s) | set(shared[0]) if s.get(k) != shared[0].get(k)})
        raise UpstreamError(f"the shards of {ref} differ in their settings: {keys}")
    settings = cards[0]["settings"]
    name = ROWS[settings["method"]][0]
    per_shard, rows_of = [], {}
    for d in dirs:
        papers = _rows(d, PAPERS_FILE)
        per_shard.append(papers)
        held = {p["paper_id"] for p in papers}
        for r in _rows(d, name):
            if r["paper_id"] not in held:
                raise UpstreamError(f"{run_ref(d)}: a row of paper {r['paper_id']}, which is not in its {PAPERS_FILE}")
            rows_of.setdefault(r["paper_id"], []).append(r)
    papers = {}
    for p in _interleave(per_shard):
        if p["paper_id"] in papers:
            raise UpstreamError(f"paper {p['paper_id']} is held by two shards of {ref}")
        papers[p["paper_id"]] = p
    if len(papers) != settings["n_papers_all"]:
        raise UpstreamError(f"the shards of {ref} hold {len(papers)} papers, the run has {settings['n_papers_all']}")
    pool = people_results.load_options(settings["pool_run"])["options"]
    out = []
    for pid, p in papers.items():
        _check_pool(pid, p, pool.get(pid, []))
        out += _paper_scores(pid, p, rows_of.pop(pid, []), settings)
    return {"card": cards[0], "runs": [run_ref(d) for d in dirs], "papers": papers, "rows": out}


def _interleave(shards: list[list[dict]]) -> list[dict]:
    """The papers of the shards in the input's order: shard i holds papers i-1, i-1+n, ..., so the order is the first
    of every shard, then the second of every shard, and so on."""
    out = []
    for j in range(max((len(s) for s in shards), default=0)):
        out += [s[j] for s in shards if j < len(s)]
    return out


def _check_pool(pid: str, paper: dict, options: list[dict]) -> None:
    """A paper row against the bound people run's options of the paper (load_scores)."""
    ids, texts = [o["option"] for o in options], [o["text"] for o in options]
    if (paper["candidate_ids"], paper["texts"], paper["n_candidates"], paper["empty_pool"]) != (ids, texts, len(ids), not ids):
        raise UpstreamError(f"paper {pid}: its {PAPERS_FILE} row is not its pool in the bound people run "
                            f"(ids {paper['candidate_ids'][:8]}, texts {paper['texts'][:3]}; the pool: {ids[:8]}, {texts[:3]})")


def _paper_scores(pid: str, paper: dict, rows: list[dict], settings: dict) -> list[dict]:
    """One score row per candidate of one paper (load_scores), after checking its rows against its pool and plan."""
    ids, texts, n = paper["candidate_ids"], paper["texts"], paper["n_candidates"]
    if settings["method"] == "binary":
        got = [(r["candidate_id"], r["place"], r["text"]) for r in rows]
        if got != list(zip(ids, range(n), texts)):
            raise UpstreamError(f"paper {pid}: its rows hold (candidate, place, text) {got[:3]}, its pool "
                                f"{list(zip(ids, range(n), texts))[:3]}")
        return [dict(zip(SCORE_ROW, (pid, r["candidate_id"], r["score"], None))) for r in rows]
    plan = grouping.schedule(n, settings["group_size"], settings["seed"], pid, settings["k"])
    got = [(r["window"], r["members"], r["candidate_ids"], r["shown"]) for r in rows]
    want = [(i, list(w), [ids[p] for p in w], [texts[p] for p in w]) for i, w in enumerate(plan)]
    if got != want:
        bad = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        raise UpstreamError(f"paper {pid}: window row {bad} is not its scheduled window "
                            f"({len(got)} rows, {len(want)} windows planned)")
    if not n:
        return []
    parsed = [{k: r[k] for k in ("window", "members", "status", "picked")} for r in rows]
    votes = comparative.vote_scores(parsed, n, min(n, settings["group_size"]))
    return [dict(zip(SCORE_ROW, (pid, ids[v["place"]], v["score"], v["votes"]))) for v in votes]


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and inputs, its files with every column."""
    s = card.get("settings") or {}
    method = s.get("method", "binary")
    name, columns = ROWS[method]
    what = ("scheme A: per candidate one question (is this name an author of the paper?), the log p of the whole Yes "
            "and No labels" if method == "binary" else
            f"scheme B: per paper n windows of up to {s.get('group_size')} names, every name m times and once in each "
            "position; the model copies the names it picks; the raw reply and its exact-copy parse")

    def table(cols: dict) -> list[str]:
        return ["| Column | Meaning |", "|---|---|", *(f"| `{k}` | {v} |" for k, v in cols.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        f"starts_choice, the recognize step (docs/discussions/codex/design/2026-12-16_name_selection_ab.md): {what}. "
        "Nothing is selected or scored against the true authors here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')} of {s.get('n_papers_all')}; shard: {s.get('shard')}; "
        f"limit: {s.get('limit')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')}); K {s.get('k')}; pool {s.get('pool_run')} "
        f"(lists run {s.get('lists_run')})",
        f"- prompt {s.get('prompt')} (sha256 {str(s.get('prompt_sha256'))[:12]}); version {s.get('version')}",
        f"- written: {card.get('written')}",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Files", "", f"`{PAPERS_FILE}.gz`, one row per paper:", "", *table(PAPER_COLUMNS),
        f"`{name}.gz`, one row per {'candidate' if method == 'binary' else 'window'}:", "", *table(columns),
    ])

"""What a recognize run writes and how the select step reads it back.

    data/runs/recognize/<date>_<model>_<method>-k<K>-<tag>[-smoke<N>][.shard<K>of<N>]/
        pools.jsonl.gz      one row per distinct question text: its PopQA qids and its pool (an empty pool too)
        binary.jsonl.gz     scheme A: one row per (text, option)       (shared_core.recognition.binary.ROW_COLUMNS)
        windows.jsonl.gz    scheme B: one row per (text, window)       (shared_core.recognition.comparative.ROW_COLUMNS)

``load_scores(ref, n_shards)`` reads every shard of one run and refuses a missing or incomplete shard, shards of other
settings, a text held twice or not at all, a pools file that is not the merge pool the settings bind (re-bound and
re-read here: option ids, texts, normals, qids), and a missing, duplicate or off-plan record (an option without its A
row, a window without its B row, a row whose option or window is not the pool's): a failed inference is an incomplete
run, never an abstention."""

from __future__ import annotations

from shared_core.common.answer_runs.rows import checked_rows
from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref
from shared_core.common.shards import SHARD_FIELD, shard_dir
from shared_core.recognition import binary, comparative, grouping

from ..common.answer_run import readme_text
from ..common.upstream import check_agree
from ..common.pool_binding import bind_pool
from ..common.pool_candidates import pool_rows, popqa_texts

STEP = "recognize"
POOLS_FILE = "pools.jsonl"
ROWS_FILE = {"binary": "binary.jsonl", "comparative": "windows.jsonl"}
POOL_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first PopQA question)",
    "qids": "every PopQA qid with this question text (select restores the text's pick to each)",
    "question": "the question text",
    "options": "the pool: the merge run's options of the text, each {option, text, normal}; [] for an empty pool",
}
BATCH = {"batch_index": "which batch of the run wrote the row (append_batches: a resumed run answers cut batches again)"}
ROW_COLUMNS = {
    "binary": {
        "question_id": "the text id", "candidate_id": "the merge option number (also its place in the pool)",
        "text": "the option as shown", "prompt_sha256": "sha256 of the rendered prompt's token ids (compact JSON)",
        "label_ids": "the token ids of each label, {yes, no}", "token_logps": "log p of each label token, {yes, no}",
        "l_yes": "log p of the whole Yes label", "l_no": "log p of the whole No label", "score": "l_yes - l_no",
        "label_mass": "exp(l_yes) + exp(l_no): a diagnostic only", "top_tokens": "[[id, text, prob], ...] at the first "
        "answer position", **BATCH},
    "comparative": {
        "question_id": "the text id", "window": "the window, 0 .. n-1 (grouping.schedule)",
        "members": "the pool places shown (= merge option numbers), in display order", "shown": "their texts as shown",
        "prompt_sha256": "sha256 of the rendered prompt's token ids (compact JSON)",
        "budget": "the reply's token budget: the longest shown text or the reserved reply, plus the margin",
        "text": "the reply as decoded (stop token left out)", "token_ids": "the reply's tokens",
        "token_logps": "log p of each reply token", "finish_reason": "stop or length (the budget was hit: truncated)",
        "status": "valid, partial, abstain, empty, truncated, mixed or invalid (comparative.parse_reply)",
        "picked": "window positions of the exact matches", "unmatched": "fields matching no shown text",
        "repeats": "repeated fields", **BATCH},
}
for _m, _core in (("binary", binary.ROW_COLUMNS), ("comparative", comparative.ROW_COLUMNS)):
    assert set(ROW_COLUMNS[_m]) == set(_core) | set(BATCH), f"{_m}: the README columns are not the core's row"


def _runs(ref: str, n_shards: int) -> list:
    base = resolve_run(ref)
    runs = [base] if n_shards == 1 else [shard_dir(base, k, n_shards) for k in range(1, n_shards + 1)]
    for k, r in enumerate(runs, 1):
        card = read_run_card(r)
        if card is None or card.get("status") != COMPLETE:
            raise UpstreamError(f"{run_ref(r)}: no complete recognize run (shard {k} of {n_shards})")
        want = None if n_shards == 1 else {"k": k, "n": n_shards}
        if card["settings"].get(SHARD_FIELD) != want:
            raise UpstreamError(f"{run_ref(r)} records shard {card['settings'].get(SHARD_FIELD)}, not {want}")
    return runs


def _complete_rows(settings: dict, pool: dict, rows: list[dict]) -> list[dict]:
    """The text's rows sorted by option (A) or window (B), refused unless exactly one per option / window and each
    the deterministic plan's: an A row's id and text the pool's option at that place; a B row's members the window of
    grouping.schedule(n, group_size, seed, text id, K) and its shown texts the pool's at those members."""
    method, tid, options = settings["method"], pool["text_id"], pool["options"]
    key = "candidate_id" if method == "binary" else "window"
    rows = sorted(rows, key=lambda r: r[key])
    if [r[key] for r in rows] != list(range(len(options))):
        raise UpstreamError(f"text {tid}: {key}s {[r[key] for r in rows]}, expected one per option of its "
                            f"{len(options)}")
    if method == "binary":
        bad = [r["candidate_id"] for r in rows if r["text"] != options[r["candidate_id"]]["text"]]
    else:
        plan = grouping.schedule(len(options), settings["group_size"], settings["seed"], tid, settings["k"])
        bad = [r["window"] for r in rows if list(r["members"]) != list(plan[r["window"]])
               or r["shown"] != [options[p]["text"] for p in plan[r["window"]]]]
    if bad:
        raise UpstreamError(f"text {tid}: {key}s {bad} do not match the pool and the run's plan")
    return rows


def load_scores(ref: str, n_shards: int) -> dict:
    """``{"settings", "runs", "pools" (in the run's text order), "rows" {text id: its rows}}`` of every shard of the
    recognize run ``ref`` (its reference without a shard suffix)."""
    runs = _runs(ref, n_shards)
    settings = check_agree(runs, ref)
    method = settings["method"]
    pools, rows = {}, {}
    for r in runs:
        for f in (POOLS_FILE, ROWS_FILE[method]):
            if not stored_path(r / f).exists():
                raise UpstreamError(f"{run_ref(r)}: no {f}(.gz); fetch it from Hugging Face")
        for p in checked_rows(iter_jsonl_resume(r / POOLS_FILE), POOL_COLUMNS, f"{run_ref(r)} {POOLS_FILE}"):
            if p["text_id"] in pools:
                raise UpstreamError(f"text {p['text_id']} twice in the pools of {ref}")
            pools[p["text_id"]] = p
        for row in checked_rows(iter_jsonl_resume(r / ROWS_FILE[method]), ROW_COLUMNS[method], run_ref(r)):
            rows.setdefault(row["question_id"], []).append(row)
    texts = popqa_texts(settings["limit"])
    order = [t["text_id"] for t in texts]
    if set(pools) != set(order):
        raise UpstreamError(f"{ref}: its pools hold {len(pools)} texts, the run's list {len(order)}: they do not fit")
    merge = bind_pool(settings["pool"], settings["model"], settings["k"])["options"]
    differ = [p["text_id"] for p in pool_rows(texts, merge) if pools[p["text_id"]] != p]
    if differ:
        raise UpstreamError(f"{ref}: the pools of {len(differ)} texts are not those of {settings['pool']} "
                            f"(the first: {differ[0]})")
    stray = set(rows) - set(pools)
    if stray:
        raise UpstreamError(f"{ref}: rows of texts outside its pools ({sorted(stray)[0]} ...)")
    out = {t: _complete_rows(settings, pools[t], rows.get(t, [])) for t in order}
    return {"settings": settings, "runs": runs, "pools": [pools[t] for t in order],
            "rows": {t: rs for t, rs in out.items() if rs}}


def run_readme(card: dict) -> str:
    method = (card.get("settings") or {}).get("method", "binary")
    s = card.get("settings") or {}
    text = readme_text(card, f"scheme {'A' if method == 'binary' else 'B'} recognition ({method}) of every option of "
                       f"each PopQA text's pool {s.get('pool')} (K {s.get('k')})", ROWS_FILE[method],
                       "option" if method == "binary" else "window", ROW_COLUMNS[method])
    return text + "\n".join(["", f"`{POOLS_FILE}.gz`, one row per distinct question text:", "", "| Column | Meaning |",
                             "|---|---|", *(f"| {k} | {v} |" for k, v in POOL_COLUMNS.items()), ""])

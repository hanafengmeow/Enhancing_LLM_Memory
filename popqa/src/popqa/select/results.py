"""What a select run writes and how evaluate reads it back.

    data/runs/select/<date>_<model>_<recognize tag>-<policy>-<tag>/predictions.jsonl.gz   one row per PopQA qid
"""

from __future__ import annotations

from shared_core.common.answer_runs.rows import checked_rows
from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

from ..common.answer_run import readme_text

STEP = "select"
PREDICTIONS_FILE = "predictions.jsonl"
PREDICTION_COLUMNS = {
    "qid": "the PopQA question", "text_id": "its distinct question text (every qid of a text gets the text's pick)",
    "method": "binary (scheme A) or comparative (scheme B), from the recognize run; frequency: the same-pool control",
    "k": "the pool's forced starts",
    "n_options": "the options of the text's pool", "option": "the picked merge option number (null: empty pool)",
    "text": "the picked option as shown (the method's answer; null: empty pool)", "normal": "its normal form",
    "top_score": "its score (A: L_yes - L_no; B: votes / m; frequency: generations that wrote it / K)",
    "n_tied": "options sharing the top score",
    "tie_broken": "the top was an exact tie, broken by sha256 of [seed, text_id, normal]",
    "guessed": "B only: the pool tied at zero votes, so the pick is the digest's guess, not a recognition",
    "empty_pool": "the pool has no option: an empty prediction, scored zero",
    "zero_vote": "for a guess, all_abstain, abstain_and_failed or all_failed (select/policy.py); else null",
}


def load_predictions(ref: str) -> dict:
    """``{"settings", "rows": {qid: row}}`` of a complete select run; refused: incomplete, no file, a qid twice."""
    run = resolve_run(ref)
    card = read_run_card(run)
    if card is None or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: not a complete select run")
    if not stored_path(run / PREDICTIONS_FILE).exists():
        raise UpstreamError(f"{ref}: no {PREDICTIONS_FILE}(.gz); fetch it from Hugging Face")
    rows = {}
    for r in checked_rows(iter_jsonl_resume(run / PREDICTIONS_FILE), PREDICTION_COLUMNS, run_ref(run)):
        if r["qid"] in rows:
            raise UpstreamError(f"{ref}: qid {r['qid']} twice")
        rows[r["qid"]] = r
    return {"settings": card["settings"], "rows": rows}


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    source = (f"the recognize run {s.get('scores')} ({s.get('shards')} shards)" if s.get("scores")
              else f"the option frequencies of the merge run {s.get('frequency')} (the same-pool control)")
    return readme_text(card, f"the {s.get('policy')} pick of each PopQA text from {source} (pool {s.get('pool')}, "
                       f"K {s.get('k')}), restored to every qid", PREDICTIONS_FILE,
                       "PopQA question", PREDICTION_COLUMNS)

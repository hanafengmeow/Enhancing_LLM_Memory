"""What a judge run writes and how a later step reads it back.

    data/runs/judge/<date>_<model>_<tag>/verdicts.jsonl.gz   one row per distinct question text
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, run_ref

from ..common.answer_run import readme_text
from .rules import LABELS

STEP = "judge"
VERDICTS_FILE = "verdicts.jsonl"
VERDICT_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first question)",
    "n_candidates": "the texts judged for it: the answer run's candidates in order, or the one direct answer",
    "labels": "per text its label: answer (a short answer and nothing else), no_answer, unsure (left to a model)",
    "answers": "per text the answer it gives (for answer: the text without a leading 'A:' or a final full stop); null otherwise",
    "how": "per text who decided its label: rule (judge/rules.py) or the model step that resolved an unsure text",
}


def load_verdicts(run_dir: Path) -> dict[str, dict]:
    """``{text id: row}`` of a complete judge run; refused: an incomplete run, a missing file, a text twice, a row whose
    lists are not one per text or hold another label."""
    card = read_run_card(run_dir) or {}
    if card.get("status") != COMPLETE:
        raise UpstreamError(f"{run_ref(run_dir)}: not a complete judge run")
    if not stored_path(run_dir / VERDICTS_FILE).exists():
        raise UpstreamError(f"{run_ref(run_dir)}: no {VERDICTS_FILE}(.gz); fetch it from Hugging Face")
    out = {}
    for r in iter_jsonl_resume(run_dir / VERDICTS_FILE):
        n = r["n_candidates"]
        if r["text_id"] in out or not (len(r["labels"]) == len(r["answers"]) == len(r["how"]) == n) \
                or set(r["labels"]) - set(LABELS):
            raise UpstreamError(f"{run_ref(run_dir)}: a bad row for text {r['text_id']}")
        out[r["text_id"]] = r
    return out


def run_readme(card: dict) -> str:
    return readme_text(card, "every candidate labelled by the rules (no model): answer, no_answer or unsure", VERDICTS_FILE,
                       "distinct question text", VERDICT_COLUMNS)

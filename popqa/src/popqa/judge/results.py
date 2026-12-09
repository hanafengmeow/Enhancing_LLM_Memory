"""What a judge run writes and how a later step reads it back.

    data/runs/judge/<date>_<model>_<tag>/verdicts.jsonl.gz   one row per distinct question text
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, run_ref

from ..common.answer_run import readme_text
from .review import FLAGGED
from .rules import LABELS

STEP = "judge"
VERDICTS_FILE = "verdicts.jsonl"
REVIEW_FILE = "review_answers.jsonl"          # a subagent run: the subagents' answer lines as written (item, label, answers)
VERDICT_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first question)",
    "n_candidates": "the texts judged for it: the answer run's candidates in order, or the one direct answer",
    "labels": "per text its label: answer (a short answer and nothing else), no_answer, unsure (left to a model)",
    "answers": "per text the answers it gives, a list: for answer by the rules the text itself (without a leading 'A:' or a "
               "final full stop) or the answer after an echoed question's 'A:'; for answer by a subagent the answers it "
               "copied (several when the text gives several); empty for no_answer and unsure",
    "how": "per text who decided its label: rule (judge/rules.py) or subagent (judge/review.py: a Claude subagent read it)",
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
                or set(r["labels"]) - set(LABELS) or any(not isinstance(a, list) for a in r["answers"]) \
                or any(bool(a) != (l == "answer") for l, a in zip(r["labels"], r["answers"])):
            raise UpstreamError(f"{run_ref(run_dir)}: a bad row for text {r['text_id']}")
        out[r["text_id"]] = r
    return out


def run_readme(card: dict) -> str:
    what = ("every candidate labelled by the rules (no model): answer, no_answer or unsure"
            if (card.get("settings") or {}).get("labeller") != "subagent" else
            f"the labels of the judge run reviewed ({', '.join(card.get('upstream_runs') or [])}), with the candidates "
            f"of the review scope {card.get('review_scope', FLAGGED)} read by Claude subagents (review.py: flagged, "
            f"what the rules could not settle; wide, the rule answers a list, a label, a leading phrase or a refusal word "
            f"marks); {REVIEW_FILE}.gz holds the subagents' answer lines as written")
    return readme_text(card, what, VERDICTS_FILE, "distinct question text", VERDICT_COLUMNS)

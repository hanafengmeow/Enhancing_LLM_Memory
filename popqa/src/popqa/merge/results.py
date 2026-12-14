"""What a merge run writes and how the choose step reads it back.

    data/runs/merge/<date>_<model>_<tag>/options.jsonl.gz   one row per distinct question text
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, run_ref

from ..common.answer_run import readme_text

STEP = "merge"
OPTIONS_FILE = "options.jsonl"
OPTION_ROW_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first question)",
    "n_candidates": "the candidates of the answer run that entered for this text (all, or the first first_candidates)",
    "n_unsure": "candidates the judge left unsure (they give no option)",
    "n_non_english": "answers left out because they hold a letter of a script other than Latin (merge/options.non_english)",
    "options": "the distinct answers, most candidates first (ties: the first candidate first); each {option, text, "
               "normal, candidates, spellings}",
}
OPTION_COLUMNS = {
    "option": "its number, 0 = the answer the most candidates gave",
    "text": "how it is shown: the spelling most of its candidates wrote (a tie: the first), white space collapsed, a '; ' "
            "inside it written ', '",
    "normal": "its normal form (common/normal.py): the key that groups the candidates",
    "candidates": "the candidates that give it (their places in the answer run, 0 = the greedy start)",
    "spellings": "every spelling its candidates wrote, with how many wrote it",
}


def load_options(run_dir: Path) -> dict[str, dict]:
    """``{text id: row}`` of a complete merge run; refused: an incomplete run, a missing file, a text twice."""
    if (read_run_card(run_dir) or {}).get("status") != COMPLETE:
        raise UpstreamError(f"{run_ref(run_dir)}: not a complete merge run")
    if not stored_path(run_dir / OPTIONS_FILE).exists():
        raise UpstreamError(f"{run_ref(run_dir)}: no {OPTIONS_FILE}(.gz); fetch it from Hugging Face")
    out = {}
    for r in iter_jsonl_resume(run_dir / OPTIONS_FILE):
        if r["text_id"] in out:
            raise UpstreamError(f"{run_ref(run_dir)}: text {r['text_id']} twice")
        out[r["text_id"]] = r
    return out


def run_readme(card: dict) -> str:
    cols = {**OPTION_ROW_COLUMNS, **{f"options[].{k}": v for k, v in OPTION_COLUMNS.items()}}
    return readme_text(card, "per distinct question text the options of the choice question", OPTIONS_FILE,
                       "distinct question text", cols)

"""What an evaluate run writes.

    data/runs/evaluate/<date>_<model>_<tag>/questions.jsonl.gz   one row per question (19,865): every score (Hugging Face)
    data/runs/evaluate/<date>_<model>_<tag>/summary.csv          per group and metric: greedy, method, difference, interval (git)
    data/runs/evaluate/<date>_<model>_<tag>/counts.csv           per group: refusals, unsure, candidate 0, the method's kinds of answer (git)
    data/runs/evaluate/<date>_<model>_<tag>/positions.csv        the place of the chosen option in the order shown (git)
"""

from __future__ import annotations

from ..common.answer_run import readme_text

STEP = "evaluate"
QUESTIONS_FILE, SUMMARY_FILE, COUNTS_FILE, POSITIONS_FILE = "questions.jsonl", "summary.csv", "counts.csv", "positions.csv"
COUNTS_COLUMNS = ("group", "questions", "greedy_refusal", "greedy_unsure", "greedy_differs_from_candidate0",
                  "method_exact", "method_contained", "method_abstain", "method_several", "method_other", "method_single",
                  "method_no_options")
POSITIONS_COLUMNS = ("n_shown", "position", "choices", "share")
SUMMARY_COLUMNS = {
    "group": "the questions: one source (popqa, popqa-disamb, entityqa, witqa), PopQA's 1,399 originals with s_pop < 100, "
             "or LongTailQA's set (its 939 unrewritten originals and 460 rewritten questions)",
    "metric": "main_text, strict_text, main_answer or strict_answer (evaluate/scoring.py, tables.py: score and channel)",
    "n": "questions scored on both sides (the answer channel leaves out direct answers the judge left unsure)",
    "greedy": "the mean score of the direct answer",
    "method": "the mean score of the method's choice (each question: the mean over its orders)",
    "diff": "method minus greedy, the mean over the questions",
    "ci_low": "the lower end of the bootstrap interval of diff (blocks of questions sharing a subject or a text)",
    "ci_high": "the upper end",
}


def run_readme(card: dict) -> str:
    return readme_text(card, "every question scored, the direct answer against the method's choice", SUMMARY_FILE,
                       "group and metric", SUMMARY_COLUMNS)

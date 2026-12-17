"""What an evaluate run writes.

    data/runs/evaluate/<date>_<model>_<tag>/questions.jsonl.gz   one row per question (19,865): every score (Hugging Face)
    data/runs/evaluate/<date>_<model>_<tag>/summary.csv          per group, side and metric: greedy, the side, difference, interval (git)
    data/runs/evaluate/<date>_<model>_<tag>/counts.csv           per group: refusals, unsure, candidate 0, the method's kinds of answer (git)
    data/runs/evaluate/<date>_<model>_<tag>/positions.csv        the place of the chosen option in the order shown (git)
    data/runs/evaluate/<date>_<model>_<tag>/transitions.csv      a select run as the method only: per group, the
                                                                 transitions from the direct answer and the guesses (git)
"""

from __future__ import annotations

from ..common.answer_run import readme_text

STEP = "evaluate"
QUESTIONS_FILE, SUMMARY_FILE, COUNTS_FILE, POSITIONS_FILE = "questions.jsonl", "summary.csv", "counts.csv", "positions.csv"
TRANSITIONS_FILE = "transitions.csv"
COUNTS_COLUMNS = ("group", "questions", "greedy_refusal", "greedy_unsure", "greedy_differs_from_candidate0",
                  "method_exact", "method_contained", "method_abstain", "method_several", "method_other", "method_single",
                  "method_no_options")
POSITIONS_COLUMNS = ("n_shown", "position", "choices", "share")
TRANSITIONS_MEANING = {
    "group": "as summary.csv", "method": "the select run's method: binary (A), comparative (B) or frequency (the control)",
    "questions": "the questions of the group",
    "resolved": "those whose direct answer the judge resolved (the answer channel)",
    "correct_to_correct": "of the resolved: the direct answer and the pick both correct (main_answer)",
    "correct_to_incorrect": "the direct answer correct, the pick not", "incorrect_to_correct": "the pick correct, the "
    "direct answer not", "incorrect_to_incorrect": "neither correct",
    "scored": "A and frequency: picks from a score of every option (empty for B)", "scored_correct": "of them, correct",
    "voted": "B: picks with at least one vote (empty for A and frequency)", "voted_correct": "of them, correct",
    **{k: v for kind, what in (("all_abstain", "every window a valid NO_MATCH"),
                               ("abstain_and_failed", "some NO_MATCH, the other windows failed replies"),
                               ("all_failed", "no valid reply at all"))
       for k, v in ((kind, f"B: zero-vote guesses where {what} (a guess, never a recognition)"),
                    (f"{kind}_correct", "of them, correct"))},
    "empty_pool": "questions whose pool is empty (scored zero)",
}
TRANSITIONS_COLUMNS = tuple(TRANSITIONS_MEANING)
SUMMARY_COLUMNS = {
    "group": "the questions: one source (popqa, popqa-disamb, entityqa, witqa), PopQA's 1,399 originals with s_pop < 100, "
             "or LongTailQA's set (its 939 unrewritten originals and 460 rewritten questions)",
    "side": "what is compared with the direct answer: method (the written choice) or the order-free selector, fwd_sum "
            "or fwd_mean (the option with the best forward score of its candidates, whole or per token; selector.py)",
    "metric": "main_text or main_answer (evaluate/scoring.py, tables.py: Mallen's rule in the text or the answer channel; "
              "the selectors have the answer channel only)",
    "n": "questions scored on both sides (the answer channel leaves out direct answers the judge left unsure)",
    "greedy": "the mean score of the direct answer",
    "side_mean": "the mean score of the side (the method: each question's mean over its orders)",
    "diff": "the side minus greedy, the mean over the questions",
    "ci_low": "the lower end of the bootstrap interval of diff (blocks of questions sharing a subject or a text)",
    "ci_high": "the upper end",
}


COUNTS_MEANING = {
    "group": "as summary.csv",
    "questions": "the questions of the group",
    "greedy_refusal": "share of direct answers that are refusals (judge rules or 'none')",
    "greedy_unsure": "share of direct answers the judge left unsure (no answer channel for them)",
    "greedy_differs_from_candidate0": "share of texts whose direct answer differs from the answer run's candidate 0",
    **{f"method_{h}": f"share of the method's answers (over its orders) read as {h} (method.py)"
       for h in ("exact", "contained", "abstain", "several", "other", "single", "no_options")},
}
POSITIONS_MEANING = {
    "n_shown": "options shown in the order", "position": "the chosen option's place (0 = first)",
    "choices": "choices naming an option at that place, each text counted once",
    "share": "of that n_shown's choices (with no position effect, 1 / n_shown)",
}
QUESTION_EXTRA = {
    "method_how / method_written / method_order / method_option / method_position / method_n_shown":
        "per answer of the method (one per order, or one for a text with fewer than 2 options): how the written text "
        "was read, the text, the order, the option it names, that option's place in the order shown, the options shown",
    "greedy_answer / greedy_answers": "the judge's first answer of the direct reply / all its answers in order (main "
        "counts any of them)",
    "greedy_refusal, greedy_is_candidate0": "the direct answer is a refusal; it equals the answer run's candidate 0",
    "greedy_* / method_* scores": "main_text, main_answer (tables.py)",
    "fwd_sum_* / fwd_mean_*": "the order-free selector by the candidates' whole / per-token forward score (selector.py): "
        "the option it picks (option, text; null when the text has no option) and its main_answer",
}


def run_readme(card: dict) -> str:
    text = readme_text(card, "every question scored, the direct answer against the method's choice and against the "
                       "order-free forward-score selectors (fwd_sum, fwd_mean)", SUMMARY_FILE,
                       "group, side and metric", SUMMARY_COLUMNS)
    extra = ["", f"`{COUNTS_FILE}`, one row per group:", "", "| Column | Meaning |", "|---|---|",
             *(f"| {k} | {v} |" for k, v in COUNTS_MEANING.items()), "",
             f"`{POSITIONS_FILE}`, one row per (options shown, place):", "", "| Column | Meaning |", "|---|---|",
             *(f"| {k} | {v} |" for k, v in POSITIONS_MEANING.items()), "",
             f"`{QUESTIONS_FILE}.gz`, one row per question (besides its fields from the reader):", "",
             "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in QUESTION_EXTRA.items()), ""]
    if "select_run" in (card.get("settings") or {}):          # a select run as the method (a choose run: unchanged)
        extra += [f"The method is the select run {card['settings']['select_run']}; each question row also holds "
                  "method_guessed (the pick is a zero-vote guess), method_zero_vote (its kind) and transition "
                  "(tables.transition).", "",
                  f"`{TRANSITIONS_FILE}`, one row per group:", "", "| Column | Meaning |", "|---|---|",
                  *(f"| {k} | {v} |" for k, v in TRANSITIONS_MEANING.items()), ""]
    return text + "\n".join(extra)

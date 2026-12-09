"""What a choose run writes.

    data/runs/choose/<date>_<model>_<tag>[.shard<K>of<N>]/choices.jsonl.gz   one row per (text, order)
"""

from __future__ import annotations

from ..common.answer_run import readme_text

STEP = "choose"
CHOICES_FILE = "choices.jsonl"
CHOICE_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first question)",
    "order": "which order of its options (0 .. min(options, n_orders) - 1; the run's n_orders is in its settings)",
    "shift": "the rotation of the text's seeded base order this order is",
    "shown": "the option numbers (the merge run's) in the order shown",
    "n_options": "the options shown",
    "batch_index": "which batch asked it",
    "max_new_tokens": "this question's token limit: its longest option's tokens plus margin_tokens (a batch is generated to "
                      "the largest limit of its questions, so an answer may run past its own)",
    "text": "what the model wrote, as written (an option, 'none', or anything else: read in evaluate)",
    "token_ids": "the written tokens, up to the end token",
    "finish_reason": "stop (the model ended) or length (cut at the batch's token limit)",
    "stop_token_id": "the end token written (null when cut)",
    "n_tokens": "len(token_ids)",
    "forward_sum": "log p of the written tokens plus the end-of-turn token after the question (one forward pass)",
    "forward_mean": "forward_sum / (n_tokens + 1)",
    "score_tokens": "the tokens the forward pass read",
    "token_logps": "the log p of every scored token, the end-of-turn token last",
}


def run_readme(card: dict) -> str:
    n = (card.get("settings") or {}).get("n_orders", "n_orders")
    return readme_text(card, f"the choice question over each text's options, in up to {n} orders", CHOICES_FILE,
                       "(distinct text, order)", CHOICE_COLUMNS)

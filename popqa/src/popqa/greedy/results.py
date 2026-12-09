"""What a greedy run writes and how a later step reads it: the file, every column with its meaning, and the run's
README.

    data/runs/greedy/<date>_<model>_<tag>[.shard<K>of<N>]/greedy.jsonl.gz   one row per distinct question text
"""

from __future__ import annotations

from ..common.answer_run import readme_text

STEP = "greedy"
GREEDY_FILE = "greedy.jsonl"
GREEDY_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first question, popqa.common.questions.texts); its reply "
               "belongs to every question with this text",
    "batch_index": "which batch answered it (0, 1, ...; batch_size texts each, in the run's text order)",
    "text": "the reply exactly as the model wrote it, special tokens left out, cut at the first end token",
    "token_ids": "the reply's token ids, up to its end token",
    "finish_reason": "stop (the model ended the reply) or length (cut at max_new_tokens)",
    "stop_token_id": "the end token the model wrote (null when cut)",
    "n_tokens": "the reply's tokens, up to its end token",
    "forward_sum": "log p of the reply's tokens plus the end-of-turn token after the open question (one forward pass)",
    "forward_mean": "forward_sum / (n_tokens + 1)",
    "score_tokens": "the tokens the forward pass read: the prompt, the reply and the end token",
    "token_logps": "the log p of every scored token in order, the end-of-turn token last",
}


def run_readme(card: dict) -> str:
    return readme_text(card, "one greedy reply per distinct question text (the direct answer)", GREEDY_FILE,
                       "distinct question text", GREEDY_COLUMNS)

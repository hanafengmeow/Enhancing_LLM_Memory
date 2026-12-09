"""What an answer run writes and how a later step reads it: the file, every column with its meaning (a row's
``candidates`` hold CANDIDATE_COLUMNS each), and the run's README.

    data/runs/answer/<date>_<model>_<tag>[.shard<K>of<N>]/candidates.jsonl.gz   one row per distinct question text
"""

from __future__ import annotations

from ..common.answer_run import readme_text

STEP = "answer"
CANDIDATES_FILE = "candidates.jsonl"
ANSWER_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first question, popqa.common.questions.texts); its "
               "candidates belong to every question with this text",
    "batch_index": "which batch answered it (0, 1, ...; batch_size texts each, in the run's text order)",
    "prompt_tokens": "the open question's tokens in the chat template",
    "candidates": "the n_candidates candidates, most likely start first (columns below); candidate 0's start is the "
                  "model's most likely first token unless that is a stop, special or white-space token (start.rank 1)",
}
CANDIDATE_COLUMNS = {
    "candidate": "its place, 0 = the most likely start",
    "start": "the forced first token: {token_id, text, logp (its log p after the question), rank (its place among all "
             "tokens of the vocabulary, 1 = most likely)}",
    "text": "the candidate as the model wrote it: the forced token and its greedy continuation, special tokens left out",
    "token_ids": "the forced token and the generated tokens, up to the end token",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens tokens in all)",
    "stop_token_id": "the end token the model wrote (null when cut)",
    "n_tokens": "len(token_ids)",
    "forward_sum": "log p of token_ids plus the end-of-turn token after the open question (one forward pass)",
    "forward_mean": "forward_sum / (n_tokens + 1)",
    "score_tokens": "the tokens the forward pass read: the prompt, the candidate and the end token",
    "token_logps": "the log p of every scored token in order, the end-of-turn token last",
}


def run_readme(card: dict) -> str:
    cols = {**ANSWER_COLUMNS, **{f"candidates[].{k}": v for k, v in CANDIDATE_COLUMNS.items()}}
    return readme_text(card, "the forced-start candidates of every distinct question text", CANDIDATES_FILE,
                       "distinct question text", cols)

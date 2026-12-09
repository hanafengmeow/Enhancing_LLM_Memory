"""What a sample run writes and how a later step reads it: the file, every column with its meaning, and the run's
README.

    data/runs/sample/<date>_<model>_<tag>[.shard<K>of<N>]/samples.jsonl.gz   one row per (distinct text, sample index)
"""

from __future__ import annotations

from ..common.answer_run import readme_text

STEP = "sample"
SAMPLES_FILE = "samples.jsonl"
SAMPLE_COLUMNS = {
    "text_id": "the distinct question text (the qid of its first question, popqa.common.questions.texts); its samples "
               "belong to every question with this text",
    "sample_index": "which of the text's n_samples answers (0 .. n_samples-1)",
    "batch_index": "which batch drew it (0, 1, ...; batch_size rows each, rows in text order, then sample order)",
    "batch_seed": "the seed set before that batch's generate (sampling.batch_seed of the batch's first row: base seed, "
                  "text id, sample index; run.json settings.seed_rule)",
    "text": "the answer exactly as the model wrote it, special tokens left out, cut at the first end token",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "n_tokens": "the answer's tokens, up to its end token",
    "token_ids": "the answer's tokens (n_tokens of them), the end token left out",
    "token_logp": "the natural-log probability of each token in token_ids under the model's own next-token "
                  "distribution (before the temperature), one number per token, in the shortest form that reads back as "
                  "the same float32",
    "end_logp": "the same for the end token the answer stopped at; null when it was cut at max_new_tokens",
}


def run_readme(card: dict) -> str:
    return readme_text(card, "n_samples sampled answers per distinct question text at one temperature", SAMPLES_FILE,
                       "(distinct text, sample index)", SAMPLE_COLUMNS)

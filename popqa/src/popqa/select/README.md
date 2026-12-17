# select

CPU: one answer per PopQA text from a recognize run's scores (top1, exact ties by sha256 of [seed, text_id, normal];
a zero-vote pick of scheme B marked guessed), restored to every qid of the text (design:
docs/discussions/codex/design/2026-12-16_name_selection_ab.md 7.2). Read by evaluate through
`results.load_predictions`. Columns: results.py.

    python popqa/scripts/select/run.py --exp select_v1.yaml --scores recognize/<run id> --shards N

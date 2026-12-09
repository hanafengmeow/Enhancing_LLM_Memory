# greedy: the direct answer (GPU)

For every distinct question text (popqa/docs/designdoc.md, "The questions": 18,647 texts for 19,865 questions), one
greedy reply to the open question, the baseline both methods are compared with. Plain greedy whatever the model's
generation_config holds (common/decoding.py `GREEDY`), and the reply's forward score (common/forward.py). Nothing is
judged or scored here.

| File | What |
|---|---|
| `pipeline.py` | `run_greedy`: the experiment file, the texts (or a smoke set, or one shard), the replies batch by batch, the run record |
| `results.py` | the file name, every column, the run's README |

Reads: popqa/data/inputs/ through common/questions.py (the method view: no gold answer). Writes:
`data/runs/greedy/<date>_<model>_<tag>[.shard<K>of<N>]/greedy.jsonl.gz`, `run.json`, `README.md`.
Run: `python popqa/scripts/greedy/run.py --exp greedy_all.yaml [--limit 200 | --shard K/N] [--accept-code-change REASON]`.

## Metrics

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question); its reply belongs to every question with this text |
| batch_index | which batch answered it |
| text, token_ids, finish_reason, stop_token_id, n_tokens | the reply as written, cut at its first end token |
| forward_sum, forward_mean, score_tokens, token_logps | the reply's forward score: the log p of its tokens and of the end-of-turn token |

# answer: the forced starts (GPU)

For every distinct question text, starts_choice's forced starts on popqa's open question (popqa/docs/designdoc.md,
answer): the `n_candidates` most likely distinct first answer tokens (text stripped, lower case; stop, special and
white-space tokens left out), each forced and continued greedily to `max_new_tokens` tokens in all, and each
candidate's forward score. The model code is common/decoding.py, copied from starts_choice (the user, 2026-12-09).
Nothing is judged, grouped, picked or scored here.

| File | What |
|---|---|
| `pipeline.py` | `run_answer`: the experiment file, the texts (or a smoke set, or one shard), the candidates batch by batch, the run record |
| `results.py` | the file name, every column (a row and each of its candidates), the run's README |

Reads: popqa/data/inputs/ through common/questions.py (the method view). Writes:
`data/runs/answer/<date>_<model>_<tag>[.shard<K>of<N>]/candidates.jsonl.gz`, `run.json`, `README.md`.
Run: `python popqa/scripts/answer/run.py --exp answer_starts_all.yaml [--limit 200 | --shard K/N] [--accept-code-change REASON]`.

## Metrics

| Column | Meaning |
|---|---|
| text_id, batch_index, prompt_tokens | the distinct text, its batch, the open question's tokens |
| candidates[].candidate | its place, 0 = the most likely start |
| candidates[].start | the forced first token: token_id, text, logp, rank (1 = the most likely token of the vocabulary) |
| candidates[].text, token_ids, finish_reason, stop_token_id, n_tokens | the candidate as written: the forced token and its greedy continuation |
| candidates[].forward_sum, forward_mean, score_tokens, token_logps | the candidate's forward score: the log p of its tokens and of the end-of-turn token |

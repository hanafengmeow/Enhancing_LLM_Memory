# sample: sampled answers (GPU)

For every distinct question text, gen_select's sampler on popqa's open question (popqa/docs/designdoc.md, sample):
`n_samples` answers at one temperature, no top-p / top-k cut unless set, one seed per batch
(`batch_seed(seed, text id, sample index of the batch's first row)`), the log p of every token under the model's own
distribution. The sampler is common/sampling.py, copied from gen_select (the user, 2026-12-09). One run per
temperature: 0.7, 1.0, 1.3, 1.6, 100 samples each (the user, 2026-12-09).

| File | What |
|---|---|
| `pipeline.py` | `run_sample`: the experiment file, the texts (or a smoke set, or one shard), the samples batch by batch, the run record |
| `results.py` | the file name, every column, the run's README |

Reads: popqa/data/inputs/ through common/questions.py (the method view). Writes:
`data/runs/sample/<date>_<model>_<tag>[.shard<K>of<N>]/samples.jsonl.gz`, `run.json`, `README.md`.
Run: `python popqa/scripts/sample/run.py --exp sample_t07_n100.yaml [--limit 200 | --shard K/N] [--accept-code-change REASON]`.

## Metrics

| Column | Meaning |
|---|---|
| text_id, sample_index | the distinct text and which of its samples |
| batch_index, batch_seed | the batch that drew it and the seed set before it |
| text, finish_reason, n_tokens, token_ids | the answer as written, cut at its first end token |
| token_logp, end_logp | the log p of each token and of the end token under the model's own distribution (before the temperature) |

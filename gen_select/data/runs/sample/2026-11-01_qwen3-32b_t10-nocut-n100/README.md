# 2026-11-01_qwen3-32b_t10-nocut-n100

gen-select Step 1 (gen_select/docs/designdoc.md): 100 sampled answers per paper, temperature 1.0, top_p None, top_k None (null = no cut); base seed 110; seed rule: torch.manual_seed(int.from_bytes(sha256('<seed>:<paper_id>:<sample_index>' of the batch's first row)[:8]) >> 1) right before each batch's generate; batches of batch_size rows in paper order, each paper's sample indices 0..n_samples-1 in order. Nothing is grouped or scored here.

- status: complete; papers: 9108; rows expected {'sample': 910800}, written {'sample': 910800}
- max_new_tokens 96; batch_size 128
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt sha256 611c755bd69f014ed1a24427e0cf789c81577ec20149c12eb058778a34df1a61
- experiment file: gen_select/config/experiments/sample_t10_nocut_n100.yaml; code commit: df278f503c13a75b446e6c4f32340574a39583e0
- merged from 4 shards (sample/2026-11-01_qwen3-32b_t10-nocut-n100.shard1of4, sample/2026-11-01_qwen3-32b_t10-nocut-n100.shard2of4, sample/2026-11-01_qwen3-32b_t10-nocut-n100.shard3of4, sample/2026-11-01_qwen3-32b_t10-nocut-n100.shard4of4); batch_index and batch_seed are the shard's

## Columns

`samples.jsonl` (.gz once complete), one row per (paper, sample index):

| Column | Meaning |
|---|---|
| paper_id | the paper (papers_9108.csv) |
| sample_index | which of the paper's n_samples answers (0 .. n_samples-1; in a combined run, the source run's index plus its first_index in settings.combined_from) |
| batch_index | which batch drew it (0, 1, ...; batch_size rows each, rows in paper order, then sample order; in a run merged from shards, the batch of its shard; in a combined run, of its source run) |
| batch_seed | the seed set before that batch's generate (sampling.batch_seed of the batch's first row; run.json settings.seed_rule; in a merged run, of its shard's batch; in a combined run, of its source run's batch) |
| text | the answer exactly as the model wrote it, special tokens left out, cut at the first end token |
| finish_reason | stop (the model ended the answer) or length (cut at max_new_tokens) |
| n_tokens | the answer's tokens, up to its end token |
| token_ids | the answer's tokens (n_tokens of them), the end token left out |
| token_logp | the natural-log probability of each token in token_ids under the model's own next-token distribution (before the temperature and the top-p / top-k cut), one number per token, in the shortest form that reads back as the same float32 |
| end_logp | the same for the end token the answer stopped at; null when it was cut at max_new_tokens |

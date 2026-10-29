# 2026-10-29_qwen3-32b_t07-p08-k20-n70

gen-select Step 1 (gen_select/docs/designdoc.md): answers of several runs of one setting, one after the other per paper: sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4 (base seed 42, batch size 128) as sample indices 0..29; sample/2026-10-29_qwen3-32b_t07-p08-k20-plus40 (base seed 43, batch size 128) as sample indices 30..69; temperature 0.7, top_p 0.8, top_k 20; batch_index and batch_seed are the source run's. Nothing is grouped or scored here.

- status: complete; papers: 9108; rows expected {'sample': 637560}, written {'sample': 637560}
- max_new_tokens 96; batch_size 128
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt sha256 611c755bd69f014ed1a24427e0cf789c81577ec20149c12eb058778a34df1a61
- experiment file: gen_select/config/experiments/sample_combine_t07_p08_k20_n70.yaml; code commit: ae3333163856900ec5af45dcac78df22c212843e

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

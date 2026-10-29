# 2026-10-28_qwen3-32b_t10-nocut

gen-select Step 1 (gen_select/docs/designdoc.md): answers converted from another team's run (github.com/dd5993120-creator/cs7980 data/outputs/g4_bf16/samples/ (run_meta.json of 2026-10-26)), generated with vLLM 0.32.0, torch 2.13.0+cu130, Qwen/Qwen3-32B bf16, one RTX PRO 6000 Blackwell; a seed per paper; two VMs (chunks 000-005 and 006-018); prompt not recorded; as the source states it: max_new_tokens 96, temperature 1.0, top_p None, top_k None (null = no cut). The columns batch_index, batch_seed, token_ids, token_logp and end_logp are null (no log p: the probability rule refuses this run); the torch, transformers and gpu of run.json are the converter's, not the generation's. Nothing is grouped or scored here.

- status: complete; papers: 9108; rows expected {'sample': 455400}, written {'sample': 455400}
- max_new_tokens 96; batch_size None
- model: qwen3-32b (revision None); prompt sha256 None
- experiment file: gen_select/config/experiments/sample_convert_t10_nocut.yaml; code commit: 21b2ea629ed19afbc15aa3df2e5a27c2435d9cc2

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

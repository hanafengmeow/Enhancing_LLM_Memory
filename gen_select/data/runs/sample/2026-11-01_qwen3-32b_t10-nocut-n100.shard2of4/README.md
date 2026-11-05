# 2026-11-01_qwen3-32b_t10-nocut-n100.shard2of4

gen-select Step 1 (gen_select/docs/designdoc.md): 100 sampled answers per paper, temperature 1.0, top_p None, top_k None (null = no cut); base seed 110; seed rule: torch.manual_seed(int.from_bytes(sha256('<seed>:<paper_id>:<sample_index>' of the batch's first row)[:8]) >> 1) right before each batch's generate; batches of batch_size rows in paper order, each paper's sample indices 0..n_samples-1 in order. Nothing is grouped or scored here.

- status: complete; papers: 2277; rows expected {'sample': 227700}, written {'sample': 227700}
- max_new_tokens 96; batch_size 128
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt sha256 611c755bd69f014ed1a24427e0cf789c81577ec20149c12eb058778a34df1a61
- experiment file: gen_select/config/experiments/sample_t10_nocut_n100.yaml; code commit: df278f503c13a75b446e6c4f32340574a39583e0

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

## Code changes accepted

This run was continued across code commits whose differing files can change a run's rows in general; the user accepted each one with `--accept-code-change` (run.json `code_changes_accepted`, the same order):

- 2026-11-04T19:10:20: commit `85b988827` -> `df278f503`, files `gen_select/config/experiments/evaluate_temperature_sweep.yaml`, `gen_select/scripts/evaluate/figures.py`, `gen_select/scripts/evaluate/run.py`, `gen_select/src/gen_select/evaluate/__init__.py`, `gen_select/src/gen_select/evaluate/estimators.py`, `gen_select/src/gen_select/evaluate/figures.py`, `gen_select/src/gen_select/evaluate/pipeline.py`, `gen_select/src/gen_select/evaluate/results.py`, `gen_select/src/gen_select/evaluate/scoring.py`, `gen_select/src/gen_select/evaluate/summary.py`, `gen_select/src/gen_select/group/results.py`; reason: 85b9888 to df278f5 adds only the evaluate step (gen_select/src/gen_select/evaluate, gen_select/scripts/evaluate, evaluate_temperature_sweep.yaml) and one import line in group/results.py; the sampling code, the sample config and core/src are unchanged, so the rows this run holds and writes are the same (user, 2026-11-04)

# 2026-11-30_qwen3-32b_starts-all-v3-s12of40

starts_choice, the answer step (starts_choice/docs/designdoc.md): per paper the pool's candidate answers (starts: the most likely distinct first answer tokens, each forced and continued greedily; ordinary: the stored samples) with their forward scores. Nothing is grouped, picked or scored against the true authors here.

- status: complete; papers: 228; shard: {'k': 12, 'n': 40}; limit: None
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137)
- pool: starts, 32 candidates a paper, 96 tokens an answer
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- written: {'papers': 228, 'candidates': 7296, 'pool_tokens': 1021688, 'forward_scorings': 7296}
- experiment file: starts_choice/config/experiments/answer_starts_all_v3.yaml; code commit: 39a23ee3ffe10f3187f2685e4717e2c1cc2410b2

## Columns

`candidates.jsonl.gz`, one row per paper and candidate:

| Column | Meaning |
|---|---|
| paper_id | the paper |
| pool | the pool: starts (the method) or ordinary (the comparator) |
| candidate | the candidate's place in its pool, from 0 (starts: the start's place by probability; candidate 0 is the model's greedy answer when its start has rank 1, that is unless the most likely token is white space or a stop token; ordinary: the sample index) |
| text | the candidate answer (starts: the forced first token and its greedy continuation; ordinary: the stored sample as generated) |
| finish_reason | stop (the model ended the answer) or length (cut at max_new_tokens) |
| prompt_tokens | tokens of the prompt this candidate was generated from (starts: the question and the forced token) |
| new_tokens | tokens generated for it, the end-of-turn token counted when the answer stopped by itself (starts: the forced token counted) |
| start | starts only: the forced first token {token_id, text, logp, rank} (logp: its log probability after the question; rank: its place in the whole vocabulary, 1 = the most likely); null for ordinary |
| sample_index | ordinary only: the stored sample's index in gen-select's sample run; null for starts |
| token_ids | starts only: the token ids the text is decoded from, the forced token first, then the generated ones up to the end-of-turn token (not included); null for ordinary (the stored samples hold no ids) |
| overhead_tokens | tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0) |
| forward_sum | log p(the text + the end-of-turn token | the open question), summed over tokens |
| forward_mean | the same per token |
| score_tokens | tokens of that scoring pass: the question, the text and the end-of-turn token |
| token_logps | the log p of every scored token in order: the text's tokens, then the end-of-turn token (forward_sum is their sum) |

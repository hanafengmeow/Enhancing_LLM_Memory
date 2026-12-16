# 2026-12-16_mistral-small-3.2-24b_starts-all-v3-s11of40

starts_choice, the answer step (starts_choice/docs/designdoc.md): per paper the pool's candidate answers (starts: the most likely distinct first answer tokens, each forced and continued greedily; ordinary: the stored samples) with their forward scores. Nothing is grouped, picked or scored against the true authors here.

- status: complete; papers: 228; shard: {'k': 11, 'n': 40}; limit: None
- model: mistral-small-3.2-24b (revision 95a6d26c4bfb886c58daf9d3f7332c857cb27b43)
- pool: starts, 32 candidates a paper, 96 tokens an answer
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- written: {'papers': 228, 'candidates': 7296, 'pool_tokens': 926190, 'forward_scorings': 7295}
- experiment file: starts_choice/config/experiments/answer_starts_all_v3_mistral24b.yaml; code commit: 9b02bb4f7d8fcee90ab68cffe4f6562bf0b0c855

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
| stop_token_id | starts only: the end-of-turn token the continuation stopped at (one of the generation_config's stop tokens or of the chat template's turn-end tokens, model_profile.turn_end_ids); null when cut at max_new_tokens, and for ordinary (runs before 2026-12-07 lack the column) |
| overhead_tokens | tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0) |
| forward_sum | log p(the text + the end-of-turn token | the open question), summed over tokens |
| forward_mean | the same per token |
| score_tokens | tokens of that scoring pass: the question, the text and the end-of-turn token |
| token_logps | the log p of every scored token in order: the text's tokens, then the end of the answer (the log of the summed probability of the template's turn-end tokens; one token for Qwen and Gemma) (forward_sum is their sum) |

# 2026-12-18_mistral-small-3.2-24b_comparative-k16-v2-s4of34

starts_choice, the recognize step (docs/discussions/codex/design/2026-12-16_name_selection_ab.md): scheme B: per paper n windows of up to 8 names, every name m times and once in each position; the model copies the names it picks; the raw reply and its exact-copy parse. Nothing is selected or scored against the true authors here.

- status: complete; papers: 268 of 9108; shard: {'k': 4, 'n': 34}; limit: None
- model: mistral-small-3.2-24b (revision 95a6d26c4bfb886c58daf9d3f7332c857cb27b43); K 16; pool people/2026-12-16_mistral-small-3.2-24b_starts-first16-v3 (lists run lists/2026-12-16_mistral-small-3.2-24b_starts-first16-v3)
- prompt recognize_comparative_v2.txt (sha256 a002204dbee4); version v2
- written: {'papers': 268, 'empty_pools': 0, 'windows': 16570, 'statuses': {'abstain': 6023, 'invalid': 13, 'partial': 76, 'truncated': 22, 'valid': 10436}}
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98), starts_choice/config/prompts/recognize_comparative_v2.txt (a002204d)
- experiment file: starts_choice/config/experiments/recognize_comparative_v2.yaml; code commit: e8ee33ad24b2e4f6f0772eebd8bff0ca2abf7418

## Files

`papers.jsonl.gz`, one row per paper:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `n_candidates` | n, the candidates of its pool (people options of the bound run, one spelling each) |
| `candidate_ids` | the candidates' ids in pool order: the people run's option numbers (from 1); place i is index i |
| `texts` | the candidates' texts as shown, in pool order |
| `empty_pool` | true when the pool is a confirmed empty pool (n 0: absent from the sparse people run, counted in its papers_by_number['0'], no option in its lists run); such a paper has no row in the other file |

`windows.jsonl.gz`, one row per window:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `window` | the window's number within the paper, 0 .. n-1 (shared_core.recognition.grouping.schedule, keyed by the seed, the paper id and K) |
| `batch_index` | the batch the row was written in |
| `members` | the pool places shown, in display order (m = min(n, group_size) of them) |
| `candidate_ids` | their people option numbers, in display order |
| `shown` | their texts, in display order, joined by '; ' in the prompt |
| `prompt_sha256` | sha256 of the rendered prompt's token ids (compact JSON) |
| `prompt_tokens` | tokens of the rendered prompt |
| `budget` | the reply's token budget: the shown names joined (multi) or the longest (single), or empty_reply if longer, plus reply_margin_tokens |
| `text` | the reply as written (greedy), the stop token left out; not repaired |
| `token_ids` | the reply's token ids |
| `token_logps` | the log p of each reply token |
| `finish_reason` | stop (a turn-end or EOS token, the card's stop_ids) or length (the budget was hit: truncated) |
| `status` | the reply's parse (shared_core.recognition.schema.WINDOW_STATUSES): valid, partial, abstain, empty, truncated, mixed or invalid; only valid and partial windows vote |
| `picked` | the window positions of the exact names in the reply, once each, in reply order |
| `unmatched` | the reply's fields that match no shown name exactly |
| `repeats` | extra occurrences of an already picked name |

# 2026-12-18_mistral-small-3.2-24b_binary-k16-v1-s1of3

starts_choice, the recognize step (docs/discussions/codex/design/2026-12-16_name_selection_ab.md): scheme A: per candidate one question (is this name an author of the paper?), the log p of the whole Yes and No labels. Nothing is selected or scored against the true authors here.

- status: complete; papers: 3036 of 9108; shard: {'k': 1, 'n': 3}; limit: None
- model: mistral-small-3.2-24b (revision 95a6d26c4bfb886c58daf9d3f7332c857cb27b43); K 16; pool people/2026-12-16_mistral-small-3.2-24b_starts-first16-v3 (lists run lists/2026-12-16_mistral-small-3.2-24b_starts-first16-v3)
- prompt recognize_binary_v1.txt (sha256 0a73a1ba2992); version v1
- written: {'papers': 3036, 'empty_pools': 0, 'candidates': 175106}
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98), starts_choice/config/prompts/recognize_binary_v1.txt (0a73a1ba)
- experiment file: starts_choice/config/experiments/recognize_binary_v1.yaml; code commit: e8ee33ad24b2e4f6f0772eebd8bff0ca2abf7418

## Files

`papers.jsonl.gz`, one row per paper:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `n_candidates` | n, the candidates of its pool (people options of the bound run, one spelling each) |
| `candidate_ids` | the candidates' ids in pool order: the people run's option numbers (from 1); place i is index i |
| `texts` | the candidates' texts as shown, in pool order |
| `empty_pool` | true when the pool is a confirmed empty pool (n 0: absent from the sparse people run, counted in its papers_by_number['0'], no option in its lists run); such a paper has no row in the other file |

`binary.jsonl.gz`, one row per candidate:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `candidate_id` | the candidate's people option number |
| `place` | the candidate's 0-based place in its pool (papers.jsonl candidate_ids) |
| `text` | the candidate as shown in the question |
| `batch_index` | the batch the row was written in (a resumed run answers a batch cut off while written again) |
| `prompt_sha256` | sha256 of the rendered prompt's token ids (compact JSON) |
| `label_ids` | {yes, no}: each label's token ids, tokenized alone |
| `token_logps` | {yes, no}: the log p of each label token after the prompt (and the label's earlier tokens) |
| `l_yes` | L_yes, the summed log p of the whole Yes label |
| `l_no` | L_no, the summed log p of the whole No label |
| `score` | L_yes - L_no |
| `label_mass` | exp(L_yes) + exp(L_no): the probability of the two complete labels (a diagnostic, never a filter) |
| `top_tokens` | the top_k next tokens at the first answer position, each [id, text, probability] |

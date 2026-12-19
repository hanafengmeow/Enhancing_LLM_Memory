# generate: resumable greedy generation and scoring per format cell

## What it does

Runs single-pass greedy continuation (`GREEDY`, `repetition_penalty = 1.0`, `max_new_tokens = 96`) and memory-safe teacher-forced token scoring (`logits_to_keep`) for one or more prompt cells on Paper (9,108 papers) or PopQA (13,068 distinct question texts, or 1,409 distinct surface-author texts). Each cell writes its own complete run folder, resumable batch by batch via `shared_core.common.answer_runs.batches.append_batches`.

## Reads

- `data/inputs/` verified against `data/inputs/manifest.csv`:
  - Paper: `papers_build_v3.jsonl`, `papers_tune_v3.jsonl`, `papers_test_v3.jsonl`, `minyan_split.csv`.
  - PopQA / PopQA diagnostic: `popqa_test.tsv`.
- Prompt builders receive strict method views only (`(item_id, paper_id, title, year)` or `(item_id, text_id, question[, extracted_work])`).

## Writes

`data/runs/generate/<date>_<model>_<tag>-<cell>[-smoke<N>][-s<I>of<N>]/`:
- `generations.jsonl.gz` (one row per item, gzip-compressed on completion)
- `run.json` (settings, model identity, input SHA-256s, timing/peak CUDA, expected/written counts, segments)
- `README.md` (run summary and column documentation)

## Metrics

| Column | Meaning |
|---|---|
| `item_id` | unique item identifier (`paper_id` or `popqa:<first_id>`) |
| `batch_index` | 0-based batch index inside this run or shard |
| `cell` | canonical cell name |
| `task` | task key (`paper`, `popqa`, `popqa_diag_full`, `popqa_diag_author`) |
| `suite` | experimental suite (`track_a_paper`, `track_b_paper`, `track_b_popqa`, `minyan_popqa_diag`) |
| `shot_set` | demonstration set (`zero_shot`, `fewshot_main`, `fewshot_alt_bib3x1`, `popqa_fewshot_3`) |
| `prompt_tokens` | encoded prompt length including single leading BOS where defined |
| `prompt_sha256` | lowercase SHA-256 hex digest of UTF-8 encoded `prompt_text` |
| `raw_text` | decoded tokens before first stop token (or string-stop prefix), special tokens omitted |
| `trimmed_text` | `raw_text` with `matched_stop_str` stripped |
| `extracted_answer` | deterministic answer from `common.parsers.extract_field` (never dropped) |
| `parse_status` | `clean`, `unclosed_eos`, `truncated_recovered`, `fallback_raw`, `placeholder`, or `empty` |
| `finish_reason` | `stop` or `length` |
| `stop_kind` | `string`, `token`, or `length` |
| `stop_token_id` | stop token id when `stop_kind` is `token`; null otherwise |
| `matched_stop_str` | stripped format stop string when `stop_kind` is `string`; null otherwise |
| `token_ids` | generated token ids kept for this row (no stop token, no padding) |
| `token_logps` | teacher-forced float32 log probability of each id in `token_ids` |
| `n_scored` | `len(token_ids)` (`0` when stopped immediately at a stop token) |
| `logp_sum` | sum of `token_logps` (`0.0` when `n_scored == 0`) |
| `logp_mean` | `logp_sum / n_scored` (null when `n_scored == 0`) |
| `stop_logp` | teacher-forced log probability of `stop_token_id` when `stop_kind` is `token`; null otherwise |

## How to run

```bash
python format_changing/scripts/generate/run.py --exp generate_paper_qwen3_32b.yaml --limit 5
python format_changing/scripts/generate/run.py --exp generate_popqa_qwen3_32b.yaml --limit 200
python format_changing/scripts/generate/run.py --exp generate_paper_qwen3_32b.yaml --cells bib3,nl_chat_0 --shard 1/4
```

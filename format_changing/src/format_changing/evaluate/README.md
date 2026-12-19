# evaluate: scoring, transitions, contrasts, stratification, and cross-model tables

## What it does

CPU-only evaluation step that loads validated `generate` shards (strictly verifying identical `model`, `model_revision`, `chat_template_sha256`, `inputs_sha256`, `limit`, `limit_strategy`, `max_new_tokens`, `batch_size`, `decoding`, `git_commit`, `inputs`, and exact `item_id` coverage, refusing smoke-vs-full mixing and Track A/B PopQA mixing), scores every item, computes pairwise Greedy transitions and oracle unions, runs paired block-bootstrap contrasts (`scheme` vs `single_factor`), and writes CSV tables.

## Reads

- Complete `generate` runs via `format_changing.generate.results.load_shards` (verified against `data/inputs/manifest.csv`).
- Gold labels from `data/inputs/` (`papers_*_v3.jsonl`, `minyan_split.csv`, `popqa_test.tsv`).
- External baselines strictly from SHA-256-verified copies registered in `data/inputs/manifest.csv` (never reading sibling experiment run directories directly): `popqa_qwen3_32b_15shot_combined_outside.jsonl.gz` (mandatory for `qwen3-32b` Track B PopQA; raises `UpstreamError` if missing, corrupted, manifest-mismatched, incomplete, or mixed-version) and optional `starts_choice_greedy_<model>.jsonl.gz` (`unavailable` when absent; raises `UpstreamError` if present and invalid).
- For `cross_model`: complete `evaluate` runs via `format_changing.evaluate.results.load_evaluate_run`.

## Writes

`data/runs/evaluate/<date>_<model>_<tag>/` (or `<date>_compare-<tag>/` for `cross_model`):
- `summary.csv`, `strata.csv`, `transitions.csv`, `contrasts.csv`, `parse_status.csv`, `oracle_union.csv`
- `reconciliation.csv` (Paper only: `score_answer` vs raw DUA panel and the model's own `nl_chat_0` baseline)
- `external_reconciliation.csv` (external baselines from verified `data/inputs/` copies: `step1_stored_greedy` for `qwen3-32b` Paper, optional `starts_choice_greedy` for Paper, and mandatory `popqa_15shot_combined_outside` for `qwen3-32b` Track B PopQA — scoring raw replies with `main_text` yielding 3,180 / 14,267, distinct from `popqa` judge-extracted `main_answer` 3,159 / 14,267)
- `popqa_diag_bibtex.csv` (PopQA Track A diagnostic BibTeX cells only: separate `parsed_bibtex_correct` vs `raw_bibtex_correct`)
- `cross_model_summary.csv`, `cross_model_contrasts.csv`, `cross_model_transitions.csv` (`cross_model` only)
- `run.json`, `README.md`

## Metrics

| Column | Meaning |
|---|---|
| `model` | model key from `core/config/models.yaml` |
| `suite` | experimental suite (`track_a_paper`, `track_b_paper`, `track_b_popqa`, `minyan_popqa_diag`) |
| `cohort` | evaluation cohort (Paper: `all_9108`, `non_example_9105`, `minyan_test_6374`, `split_v3_test_3829`, `split_v3_test_3828_no_fewshot`, `both_test_2683`, `citations_le_32`; PopQA: `all`, `surface_author`, `s_pop<100`) |
| `stratum` | stratum label (`citation_bin=...`, `tail_band=...`, `group=...`, `part=...`, `subset=...`, `relation=...`, `s_pop_band=...`, `long_tail=...`, `text_uniqueness=...`, `quality=...`) |
| `cell` | canonical cell name |
| `baseline` | baseline cell name (`nl_chat_0` or `chat0`) |
| `n` | item count |
| `n_cells` | number of cells combined in oracle union |
| `m` | mean matched true authors (`score_answer` L1-L4) |
| `h` | mean hallucinated/unmatched names (`names_once` applied) |
| `u` | mean missed true authors |
| `names` | mean deduplicated predicted names (`m + h`) |
| `m_strict` | mean strictly matched authors (L1-L3) |
| `coverage` | mean `M / (M + U)` |
| `recall` | mean `M / (M + H + U)` (`1 - HR2`) |
| `precision` | mean `M / (M + H)` over rows with at least one name |
| `precision_n` | count of rows contributing to `precision` |
| `f1` | mean `2M / (2M + H + U)` |
| `perfect` | share with `H == 0` and `U == 0` |
| `any` | share with `M >= 1` |
| `first_author` | share matching the paper's first author |
| `no_names` | share with `M + H == 0` |
| `main_correct` | PopQA Mallen substring accuracy (`clean_golds`, `first_line`) |
| `pred_words_mean` | mean word count of PopQA `first_line(extracted_answer)` |
| `pred_chars_mean` | mean character length of PopQA `first_line(extracted_answer)` |
| `refusal_rate` | share matching PopQA `NO_ANSWER` refusal rules |
| `finish_length` | count of rows with `finish_reason == "length"` |
| `finish_length_rate` | share of rows with `finish_reason == "length"` |
| `retained_m` | true authors matched in both baseline and cell |
| `recovered_m` | true authors matched only in cell |
| `lost_m` | true authors matched only in baseline |
| `net_m` | `recovered_m - lost_m` |
| `union_m` | total unique matched gold author indices across baseline and cell |
| `baseline_m` | total matched true authors in baseline |
| `cell_m` | total matched true authors in cell |
| `greedy_author_retention` | `retained_m / baseline_m` |
| `greedy_author_loss_rate` | `lost_m / baseline_m` |
| `both_hit` | papers with `M >= 1` in both baseline and cell |
| `paper_gained` | papers with `M == 0` in baseline and `M >= 1` in cell |
| `paper_lost` | papers with `M >= 1` in baseline and `M == 0` in cell |
| `neither_hit` | papers with `M == 0` in both |
| `oracle_union_any_rate` | share of papers with `M >= 1` in either baseline or cell |
| `retained_correct` | PopQA rows correct in both baseline and cell |
| `recovered_correct` | PopQA rows wrong in baseline and correct in cell |
| `lost_correct` | PopQA rows correct in baseline and wrong in cell |
| `both_wrong` | PopQA rows wrong in both |
| `net_acc` | `(recovered_correct - lost_correct) / n` |
| `greedy_loss_rate` | `lost_correct / (retained_correct + lost_correct)` |
| `oracle_union_acc` | `(retained_correct + recovered_correct + lost_correct) / n` |
| `contrast_id` | unique contrast identifier (`cell_a - cell_b`) |
| `contrast_kind` | `scheme` or `single_factor` |
| `factor` | factor label (`scheme_vs_nl_chat_0`, `scheme_vs_nl_chat_3`, `shots`, `paper_bridge`, `format`, `wrapper`) |
| `cell_a` | left-hand cell in `cell_a - cell_b` |
| `cell_b` | right-hand cell in `cell_a - cell_b` |
| `metric` | metric name compared in the contrast |
| `mean_a` | mean of `metric` for `cell_a` |
| `mean_b` | mean of `metric` for `cell_b` |
| `diff` | paired mean difference (`cell_a - cell_b`) |
| `ci_low` | lower bound of block-bootstrap CI |
| `ci_high` | upper bound of block-bootstrap CI |
| `clean_count` | count with `parse_status == "clean"` |
| `unclosed_eos_count` | count with `parse_status == "unclosed_eos"` |
| `truncated_recovered_count` | count with `parse_status == "truncated_recovered"` |
| `fallback_raw_count` | count with `parse_status == "fallback_raw"` |
| `placeholder_count` | count with `parse_status == "placeholder"` |
| `empty_count` | count with `parse_status == "empty"` |
| `clean_share` | share with `parse_status == "clean"` |
| `unclosed_eos_share` | share with `parse_status == "unclosed_eos"` |
| `truncated_recovered_share` | share with `parse_status == "truncated_recovered"` |
| `fallback_raw_share` | share with `parse_status == "fallback_raw"` |
| `placeholder_share` | share with `parse_status == "placeholder"` |
| `empty_share` | share with `parse_status == "empty"` |
| `finish_length_count` | count with `finish_reason == "length"` |
| `finish_length_share` | share with `finish_reason == "length"` |
| `stop_string_count` | count with `stop_kind == "string"` |
| `stop_token_count` | count with `stop_kind == "token"` |
| `m_raw` | un-deduplicated DUA panel mean `M` |
| `h_raw` | un-deduplicated DUA panel mean `H` |
| `u_raw` | un-deduplicated DUA panel mean `U` |
| `recall_raw` | un-deduplicated DUA panel mean `1 - HR2` |
| `any_raw` | un-deduplicated DUA panel share with `m_raw >= 1` |
| `baseline_h` | baseline mean `H` |
| `baseline_u` | baseline mean `U` |
| `baseline_recall` | baseline mean `recall` |
| `baseline_any` | baseline share with `M >= 1` |
| `baseline_m_raw` | baseline un-deduplicated DUA panel mean `M` |
| `baseline_h_raw` | baseline un-deduplicated DUA panel mean `H` |
| `baseline_u_raw` | baseline un-deduplicated DUA panel mean `U` |
| `baseline_recall_raw` | baseline un-deduplicated DUA panel mean `1 - HR2` |
| `baseline_any_raw` | baseline un-deduplicated DUA panel share with `m_raw >= 1` |
| `exact_text_match_count` | count of items with identical `extracted_answer` text |
| `exact_text_match_rate` | share of items with identical `extracted_answer` text |
| `task` | task name in `external_reconciliation.csv` (`paper` or `popqa`) |
| `external_baseline` | verified baseline key (`step1_stored_greedy`, `starts_choice_greedy`, or `popqa_15shot_combined_outside` scoring raw-reply `main_text` 3,180 / 14,267 vs judge-extracted `main_answer` 3,159 / 14,267) |
| `status` | external baseline availability (`available`, `unavailable`, or `not_applicable`) |
| `reason` | explanation when an external baseline is `unavailable` or `not_applicable` |
| `cell_primary` | cell mean primary metric (`recall` for Paper, `main_correct` for PopQA) |
| `external_primary` | external baseline mean primary metric when `status == "available"` |
| `diff_primary` | `cell_primary - external_primary` when `status == "available"` |
| `retained` | matched authors (Paper) or correct rows (PopQA) in both cell and external baseline |
| `recovered` | matched authors (Paper) or correct rows (PopQA) only in cell |
| `lost` | matched authors (Paper) or correct rows (PopQA) only in external baseline |
| `oracle_union` | `oracle_union_any_rate` (Paper) or `oracle_union_acc` (PopQA) combining cell and external baseline |
| `union_m_mean` | mean matched gold authors in multi-format union |
| `union_any_rate` | share with `M >= 1` in multi-format union |
| `baseline_m_mean` | baseline mean matched gold authors |
| `baseline_any_rate` | baseline share with `M >= 1` |
| `union_acc` | PopQA multi-format oracle union accuracy |
| `baseline_acc` | PopQA baseline accuracy |
| `extracted_correct` | PopQA diagnostic accuracy using `extracted_answer` |
| `parsed_bibtex_correct` | PopQA diagnostic accuracy using `parse_bibtex_authors` readout |
| `raw_bibtex_correct` | PopQA diagnostic accuracy using `strip_latex(bibtex_field)` readout |
| `short_alias_excluded_correct` | PopQA accuracy excluding rows with any gold alias of length <= 2 |
| `question_echo_correct` | PopQA accuracy on rows whose question contains a gold substring |

## How to run

```bash
python format_changing/scripts/evaluate/run.py --exp evaluate_paper_qwen3_32b.yaml
python format_changing/scripts/evaluate/run.py --exp evaluate_popqa_qwen3_32b.yaml
python format_changing/scripts/evaluate/run.py --exp evaluate_cross_model.yaml
```

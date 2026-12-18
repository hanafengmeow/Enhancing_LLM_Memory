# 2026-12-17_llama-3.3-70b_recognition-v1-frequency-k16-select-v1-tune

analysis score (analysis/src/analysis/score/README.md): the method's answers and the same model's own greedy answer, read and scored by the same steps; per paper the mean over the orders of its question; per citation bin the means, the paired difference (method minus baseline) and its interval over author blocks. Counts are means per paper. CPU only.

- status: complete; model: llama-3.3-70b; papers: tune (1833)
- source: recognition_select: folder starts_choice, inputs ['papers_build_v3.jsonl', 'papers_tune_v3.jsonl', 'papers_test_v3.jsonl'], select_run select/2026-12-17_llama-3.3-70b_frequency-k16-select-v1, pools {'qwen3-32b': ['people/2026-12-09_qwen3-32b_starts-first8-v3c', 'people/2026-12-09_qwen3-32b_starts-first16-v3c', 'people/2026-12-09_qwen3-32b_starts-all-v3c'], 'qwen2.5-72b': ['people/2026-12-09_qwen2.5-72b_starts-first8-v3', 'people/2026-12-09_qwen2.5-72b_starts-first16-v3', 'people/2026-12-09_qwen2.5-72b_starts-all-v3'], 'llama-3.1-8b': ['people/2026-12-16_llama-3.1-8b_starts-first8-v3', 'people/2026-12-16_llama-3.1-8b_starts-first16-v3', 'people/2026-12-16_llama-3.1-8b_starts-all-v3'], 'llama-3.3-70b': ['people/2026-12-16_llama-3.3-70b_starts-first8-v3', 'people/2026-12-16_llama-3.3-70b_starts-first16-v3', 'people/2026-12-16_llama-3.3-70b_starts-all-v3'], 'mistral-small-3.2-24b': ['people/2026-12-16_mistral-small-3.2-24b_starts-first8-v3', 'people/2026-12-16_mistral-small-3.2-24b_starts-first16-v3', 'people/2026-12-16_mistral-small-3.2-24b_starts-all-v3'], 'olmo-3.1-32b': ['people/2026-12-16_olmo-3.1-32b_starts-first8-v3', 'people/2026-12-16_olmo-3.1-32b_starts-first16-v3', 'people/2026-12-16_olmo-3.1-32b_starts-all-v3'], 'qwen3-14b': ['people/2026-12-16_qwen3-14b_starts-first8-v3', 'people/2026-12-16_qwen3-14b_starts-first16-v3', 'people/2026-12-16_qwen3-14b_starts-all-v3']}
- runs read: {'select_run': 'select/2026-12-17_llama-3.3-70b_frequency-k16-select-v1', 'pool_run': 'people/2026-12-16_llama-3.3-70b_starts-first16-v3', 'reading': "the selected spellings in option order, joined by '; ', read by the score's name reader as every method's answer; a paper with nothing selected has no names", 'changed_texts': [{'paper_id': '67df32b579a2440d8c05dcf4f5661ad3efd17ad4', 'candidate': 29, 'raw': "Daniel Král'", 'read': 'Daniel Král'}]}
- baseline: {'kind': 'answer_runs', 'answer_tag': 'starts-all-v3', 'shards': 32}; read from: ['answer/2026-12-16_llama-3.3-70b_starts-all-v3-s1of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s2of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s3of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s4of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s5of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s6of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s7of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s8of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s9of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s10of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s11of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s12of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s13of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s14of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s15of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s16of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s17of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s18of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s19of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s20of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s21of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s22of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s23of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s24of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s25of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s26of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s27of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s28of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s29of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s30of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s31of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s32of32']
- intervals: 2000 resamples of the author blocks, seed 42, level 0.95
- written: {'papers': 1833, 'bins': 13}
- answers: {'baseline_answers': 1833, 'method_answers': 1833, 'baseline_answers_no_names': 36, 'method_answers_no_names': 792, 'baseline_papers_no_precision': 36, 'method_papers_no_precision': 792}
- readers (final_answer): {}

- retained, recovered and lost gold rows (transitions.csv), counts by group: {'all': {'papers': 1833, 'retained': 164, 'recovered': 103, 'lost': 89}, 'gold_repeated': {'papers': 8, 'retained': 1, 'recovered': 4, 'lost': 3}, 'gold_same_initial': {'papers': 2, 'retained': 0, 'recovered': 0, 'lost': 0}, 'unflagged': {'papers': 1823, 'retained': 163, 'recovered': 99, 'lost': 86}}

## Rules

| Rule | As scored |
|---|---|
| names | split by the core's panel (the prior work's splitter); a name written more than once counts once (the same text on one line, single spaces, no final full stop) |
| matching | the prior work's matcher: levels L1-L4 are a true author named (M); a name matched to nobody, or only at L5 (the surname alone), is made-up (H); a true author not matched is missed (U); strict M: levels L1-L3 |
| cut answers | an answer cut at the token limit (finish_reason length) loses its last name, unless it ends in a separator |
| Answer: | a leading 'Answer:' is removed |
| none | the answer 'none' has no names (M 0, H 0, U all true authors); an item 'none' in a list is no name |
| final answer | no reader: every answer is read as written |
| per paper | the mean of each measure over the paper's answers (one an order of its question; one greedy answer) |
| baseline | the same model's own greedy answer to the open question, each name once, scored by the same steps |
| difference | method minus baseline on the same papers, paired per paper; interval: percentile bootstrap over author blocks |

- experiment file: analysis/config/experiments/score_recognition_v1.yaml; code commit: e8ee33ad24b2e4f6f0772eebd8bff0ca2abf7418

## `papers.csv`

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `part` | its part of split v3 (build, tune, test) |
| `group` | its group in the split (known, notsure, recalled, unknown; Qwen3-32B's, from its Step 1 answers) |
| `citation_bin` | its citation bin (the dataset's) |
| `block_id` | its author block in the split (papers sharing an author; the unit the intervals resample) |
| `orders` | the orders of its question that were read (0: the paper was not asked; its one answer is then what the source gives for a paper without a question) |
| `baseline_answers` | answers scored on the baseline side (1: the greedy answer) |
| `method_answers` | answers scored on the method side (one an order; 1 for a paper not asked) |
| `baseline_m` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): true authors named (M: names matched to a true author at levels L1-L4) |
| `baseline_h` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): made-up names (H: names written that match no true author, or only at level L5, the surname alone) |
| `baseline_u` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): true authors not named (U) |
| `baseline_names` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): names written, each once (M + H) |
| `baseline_m_strict` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): true authors named at levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `baseline_coverage` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): M / (M + U): the share of the true authors named (the panel's info) |
| `baseline_recall` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): M / (M + H + U): the prior work's recall accuracy, 1 - HR2 |
| `baseline_precision` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): M / (M + H): the share of the names written that are true authors; no value for an answer without names (left out of every mean; the papers left out are counted) |
| `baseline_f1` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): 2M / (2M + H + U) |
| `baseline_perfect` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): 1 when every true author is named and no name is made up (H = 0 and U = 0), else 0 |
| `baseline_any` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): 1 when at least one true author is named (M >= 1), else 0 |
| `baseline_first_author` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): 1 when the paper's first true author is matched by a name anywhere in the answer, else 0 |
| `baseline_no_names` | mean over the paper's baseline answers (the same model's own greedy answer to the open question): 1 when the answer has no names (M + H = 0: 'none', a refusal, an empty or wholly cut answer), else 0 |
| `method_m` | mean over the paper's method answers (the method's answers, one an order of the paper's question): true authors named (M: names matched to a true author at levels L1-L4) |
| `method_h` | mean over the paper's method answers (the method's answers, one an order of the paper's question): made-up names (H: names written that match no true author, or only at level L5, the surname alone) |
| `method_u` | mean over the paper's method answers (the method's answers, one an order of the paper's question): true authors not named (U) |
| `method_names` | mean over the paper's method answers (the method's answers, one an order of the paper's question): names written, each once (M + H) |
| `method_m_strict` | mean over the paper's method answers (the method's answers, one an order of the paper's question): true authors named at levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `method_coverage` | mean over the paper's method answers (the method's answers, one an order of the paper's question): M / (M + U): the share of the true authors named (the panel's info) |
| `method_recall` | mean over the paper's method answers (the method's answers, one an order of the paper's question): M / (M + H + U): the prior work's recall accuracy, 1 - HR2 |
| `method_precision` | mean over the paper's method answers (the method's answers, one an order of the paper's question): M / (M + H): the share of the names written that are true authors; no value for an answer without names (left out of every mean; the papers left out are counted) |
| `method_f1` | mean over the paper's method answers (the method's answers, one an order of the paper's question): 2M / (2M + H + U) |
| `method_perfect` | mean over the paper's method answers (the method's answers, one an order of the paper's question): 1 when every true author is named and no name is made up (H = 0 and U = 0), else 0 |
| `method_any` | mean over the paper's method answers (the method's answers, one an order of the paper's question): 1 when at least one true author is named (M >= 1), else 0 |
| `method_first_author` | mean over the paper's method answers (the method's answers, one an order of the paper's question): 1 when the paper's first true author is matched by a name anywhere in the answer, else 0 |
| `method_no_names` | mean over the paper's method answers (the method's answers, one an order of the paper's question): 1 when the answer has no names (M + H = 0: 'none', a refusal, an empty or wholly cut answer), else 0 |
| `gained` | (1 - baseline_any) x method_any: the chance that the paper goes from no true author named to at least one |
| `lost` | baseline_any x (1 - method_any): the chance that it goes from at least one true author named to none |
| `method_read` | the method's answers whose text a reader's label chose (final_answer; 0 for a source without readers) |
| `method_rule_agrees` | of those, the answers where the rule 'the last paragraph is the answer' picks what the reader picked |
| `method_cut_before_final` | of those, the answers a reader marked as cut before the final answer was given |

## `bins.csv`

| Column | Meaning |
|---|---|
| `citation_bin` | the papers' citation bin (one of the dataset's 13), or 'all' |
| `papers` | papers in the row |
| `baseline_answers` | answers scored on the baseline side, summed over the papers |
| `method_answers` | answers scored on the method side, summed over the papers |
| `baseline_answers_no_names` | of those, the answers without names (baseline) |
| `method_answers_no_names` | of those, the answers without names (method) |
| `baseline_papers_no_precision` | papers without a baseline precision (none of its baseline answers has a name): left out of baseline_precision |
| `method_papers_no_precision` | papers without a method precision (none of its method answers has a name): left out of method_precision |
| `baseline_m` | mean over the papers of baseline_m: true authors named (M: names matched to a true author at levels L1-L4) |
| `method_m` | mean over the papers of method_m |
| `d_m` | mean paired difference per paper, method_m minus baseline_m |
| `d_m_low` | lower end of the interval of d_m (percentile bootstrap over author blocks; the level is the run's) |
| `d_m_high` | upper end of that interval |
| `baseline_h` | mean over the papers of baseline_h: made-up names (H: names written that match no true author, or only at level L5, the surname alone) |
| `method_h` | mean over the papers of method_h |
| `d_h` | mean paired difference per paper, method_h minus baseline_h |
| `d_h_low` | lower end of the interval of d_h (percentile bootstrap over author blocks; the level is the run's) |
| `d_h_high` | upper end of that interval |
| `baseline_u` | mean over the papers of baseline_u: true authors not named (U) |
| `method_u` | mean over the papers of method_u |
| `d_u` | mean paired difference per paper, method_u minus baseline_u |
| `d_u_low` | lower end of the interval of d_u (percentile bootstrap over author blocks; the level is the run's) |
| `d_u_high` | upper end of that interval |
| `baseline_names` | mean over the papers of baseline_names: names written, each once (M + H) |
| `method_names` | mean over the papers of method_names |
| `d_names` | mean paired difference per paper, method_names minus baseline_names |
| `d_names_low` | lower end of the interval of d_names (percentile bootstrap over author blocks; the level is the run's) |
| `d_names_high` | upper end of that interval |
| `baseline_m_strict` | mean over the papers of baseline_m_strict: true authors named at levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `method_m_strict` | mean over the papers of method_m_strict |
| `d_m_strict` | mean paired difference per paper, method_m_strict minus baseline_m_strict |
| `d_m_strict_low` | lower end of the interval of d_m_strict (percentile bootstrap over author blocks; the level is the run's) |
| `d_m_strict_high` | upper end of that interval |
| `baseline_coverage` | mean over the papers of baseline_coverage: M / (M + U): the share of the true authors named (the panel's info) |
| `method_coverage` | mean over the papers of method_coverage |
| `d_coverage` | mean paired difference per paper, method_coverage minus baseline_coverage |
| `d_coverage_low` | lower end of the interval of d_coverage (percentile bootstrap over author blocks; the level is the run's) |
| `d_coverage_high` | upper end of that interval |
| `baseline_recall` | mean over the papers of baseline_recall: M / (M + H + U): the prior work's recall accuracy, 1 - HR2 |
| `method_recall` | mean over the papers of method_recall |
| `d_recall` | mean paired difference per paper, method_recall minus baseline_recall |
| `d_recall_low` | lower end of the interval of d_recall (percentile bootstrap over author blocks; the level is the run's) |
| `d_recall_high` | upper end of that interval |
| `baseline_precision` | mean over the papers of baseline_precision: M / (M + H): the share of the names written that are true authors; no value for an answer without names (left out of every mean; the papers left out are counted) |
| `method_precision` | mean over the papers of method_precision |
| `d_precision` | mean paired difference per paper, method_precision minus baseline_precision |
| `d_precision_low` | lower end of the interval of d_precision (percentile bootstrap over author blocks; the level is the run's) |
| `d_precision_high` | upper end of that interval |
| `baseline_f1` | mean over the papers of baseline_f1: 2M / (2M + H + U) |
| `method_f1` | mean over the papers of method_f1 |
| `d_f1` | mean paired difference per paper, method_f1 minus baseline_f1 |
| `d_f1_low` | lower end of the interval of d_f1 (percentile bootstrap over author blocks; the level is the run's) |
| `d_f1_high` | upper end of that interval |
| `baseline_perfect` | mean over the papers of baseline_perfect: 1 when every true author is named and no name is made up (H = 0 and U = 0), else 0 |
| `method_perfect` | mean over the papers of method_perfect |
| `d_perfect` | mean paired difference per paper, method_perfect minus baseline_perfect |
| `d_perfect_low` | lower end of the interval of d_perfect (percentile bootstrap over author blocks; the level is the run's) |
| `d_perfect_high` | upper end of that interval |
| `baseline_any` | mean over the papers of baseline_any: 1 when at least one true author is named (M >= 1), else 0 |
| `method_any` | mean over the papers of method_any |
| `d_any` | mean paired difference per paper, method_any minus baseline_any |
| `d_any_low` | lower end of the interval of d_any (percentile bootstrap over author blocks; the level is the run's) |
| `d_any_high` | upper end of that interval |
| `baseline_first_author` | mean over the papers of baseline_first_author: 1 when the paper's first true author is matched by a name anywhere in the answer, else 0 |
| `method_first_author` | mean over the papers of method_first_author |
| `d_first_author` | mean paired difference per paper, method_first_author minus baseline_first_author |
| `d_first_author_low` | lower end of the interval of d_first_author (percentile bootstrap over author blocks; the level is the run's) |
| `d_first_author_high` | upper end of that interval |
| `baseline_no_names` | mean over the papers of baseline_no_names: 1 when the answer has no names (M + H = 0: 'none', a refusal, an empty or wholly cut answer), else 0 |
| `method_no_names` | mean over the papers of method_no_names |
| `d_no_names` | mean paired difference per paper, method_no_names minus baseline_no_names |
| `d_no_names_low` | lower end of the interval of d_no_names (percentile bootstrap over author blocks; the level is the run's) |
| `d_no_names_high` | upper end of that interval |
| `d_precision_papers` | papers in d_precision (both sides have a precision) |
| `gained` | the papers' gained, summed: the expected number of papers gained when each is asked once |
| `lost` | the papers' lost, summed |
| `method_read` | the method's answers whose text a reader's label chose, summed |
| `method_rule_agrees` | of those, the answers where the last-paragraph rule agrees with the reader, summed |
| `method_cut_before_final` | of those, the answers marked cut before the final answer, summed |

## `transitions.csv`

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `part` | its part of split v3 (build, tune, test) |
| `citation_bin` | its citation bin (the dataset's) |
| `baseline_m` | M of the greedy answer (the baseline) |
| `method_m` | M of the method's one answer |
| `retained` | the gold rows both answers match (G & S), as a JSON list |
| `recovered` | the gold rows only the method's answer matches (S - G) |
| `lost` | the gold rows only the greedy answer matches (G - S) |
| `n_retained` | how many rows are retained; n_retained + n_lost = baseline_m |
| `n_recovered` | how many rows are recovered; n_retained + n_recovered = method_m |
| `n_lost` | how many rows are lost; n_recovered - n_lost = method_m - baseline_m |
| `gold_repeated` | the true list holds one string twice or more (each copy is its own row) |
| `gold_same_initial` | the true list holds two different strings with one surname and first initial (shared_core.authorship.names.initial_surname) |

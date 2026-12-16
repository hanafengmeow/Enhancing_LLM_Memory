# 2026-12-15_qwen3-32b_names-all-v3-partial100b

analysis score (analysis/src/analysis/score/README.md): the method's answers and the same model's own greedy answer, read and scored by the same steps; per paper the mean over the orders of its question; per citation bin the means, the paired difference (method minus baseline) and its interval over author blocks. Counts are means per paper. CPU only.

**A partial set: shards [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102] of 105 only.** The papers of the other shards are not in this run.

- status: complete; model: qwen3-32b; papers: all (8676)
- source: starts_names: folder starts_choice, inputs ['papers_build_v3.jsonl', 'papers_tune_v3.jsonl', 'papers_test_v3.jsonl'], choose_tag names-all-v3, shards 105, read_shards [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102], labels_tag names-all-v3-partial100b
- runs read: {'choose_runs': ['choose/2026-12-09_qwen3-32b_names-all-v3-s1of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s2of105', 'choose/2026-12-14_qwen3-32b_names-all-v3-s3of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s4of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s5of105', 'choose/2026-12-10_qwen3-32b_names-all-v3-s6of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s7of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s8of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s9of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s10of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s11of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s12of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s13of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s14of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s15of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s16of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s17of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s18of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s19of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s20of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s21of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s22of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s23of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s24of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s25of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s26of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s27of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s28of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s29of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s30of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s31of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s32of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s33of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s34of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s35of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s36of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s37of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s38of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s39of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s40of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s41of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s42of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s43of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s44of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s45of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s46of105', 'choose/2026-12-10_qwen3-32b_names-all-v3-s47of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s48of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s49of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s50of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s51of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s52of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s53of105', 'choose/2026-12-12_qwen3-32b_names-all-v3-s54of105', 'choose/2026-12-12_qwen3-32b_names-all-v3-s55of105', 'choose/2026-12-12_qwen3-32b_names-all-v3-s56of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s57of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s58of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s59of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s60of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s61of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s62of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s63of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s64of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s65of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s66of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s67of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s68of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s69of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s70of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s71of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s72of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s75of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s76of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s77of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s78of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s79of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s80of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s81of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s82of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s83of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s84of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s85of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s86of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s87of105', 'choose/2026-12-10_qwen3-32b_names-all-v3-s88of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s89of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s90of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s91of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s92of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s93of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s94of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s95of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s96of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s97of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s98of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s99of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s100of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s101of105', 'choose/2026-12-09_qwen3-32b_names-all-v3-s102of105'], 'options_run': 'people/2026-12-09_qwen3-32b_starts-all-v3c', 'labels_run': 'final_answer/2026-12-15_qwen3-32b_names-all-v3-partial100b', 'reading': "the reply as written; a reply in the readers' scope: the paragraph its label names", 'last_paragraph_rule': "the last paragraph is the answer ('none' when it is the word none); proposed on 2026-12-14, replaced by the readers' labels the same day, kept only to count how often it agrees with them"}
- baseline: {'kind': 'inputs'}; read from: inputs
- intervals: 2000 resamples of the author blocks, seed 42, level 0.95
- written: {'papers': 8676, 'bins': 13}
- answers: {'baseline_answers': 8676, 'method_answers': 34704, 'baseline_answers_no_names': 50, 'method_answers_no_names': 1513, 'baseline_papers_no_precision': 50, 'method_papers_no_precision': 99}
- readers (final_answer): {'labels_run': 'final_answer/2026-12-15_qwen3-32b_names-all-v3-partial100b', 'read': 32, 'rule_agrees': 29, 'cut_before_final': 0, 'none': 8, 'labels_unused': 0}

## Rules

| Rule | As scored |
|---|---|
| names | split by the core's panel (the prior work's splitter); a name written more than once counts once (the same text on one line, single spaces, no final full stop) |
| matching | the prior work's matcher: levels L1-L4 are a true author named (M); a name matched to nobody, or only at L5 (the surname alone), is made-up (H); a true author not matched is missed (U); strict M: levels L1-L3 |
| cut answers | an answer cut at the token limit (finish_reason length) loses its last name, unless it ends in a separator |
| Answer: | a leading 'Answer:' is removed |
| none | the answer 'none' has no names (M 0, H 0, U all true authors); an item 'none' in a list is no name |
| final answer | decided by a reader's label (final_answer), never by a rule; scope: a reply is read by a reader unless, after a leading 'Answer:' is removed, it is empty, is 'none', or is one clean line of names: one paragraph (no line break), not a preamble or a refusal to the core's panel (classify), without the word 'none' and without any of ( ) :; a paragraph is a line of the reply that is not blank, numbered from 1 (a line break ends a paragraph) |
| per paper | the mean of each measure over the paper's answers (one an order of its question; one greedy answer) |
| baseline | the same model's own greedy answer to the open question, each name once, scored by the same steps |
| difference | method minus baseline on the same papers, paired per paper; interval: percentile bootstrap over author blocks |

- experiment file: analysis/config/experiments/score_names_all_v3_partial100b.yaml; code commit: 9850b94b0c565c2507fd4cffc5401821b89730d8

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

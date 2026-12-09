# 2026-12-09_qwen2.5-72b_starts-first16-v3

starts_choice, the evaluate step (starts_choice/docs/designdoc.md): the method's answer of every paper scored against the true authors and compared with the model's own greedy answer. The method's score of a paper is the mean over the orders of its question of the score of the answer the model chose in each order, the option behind the number it wrote (the user, 2026-12-01).

- status: complete; papers: 9108
- choose runs: starts-first16-v3 (16 shards); lists run: lists/2026-12-09_qwen2.5-72b_starts-first16-v3
- greedy answer compared with: for any other model: candidate 0 of the model's own starts answer runs (the runs the lists run read), the forced start of rank 1 continued greedily, that is the model's greedy answer: answer/2026-12-08_qwen2.5-72b_starts-all-v3-s1of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s2of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s3of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s4of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s5of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s6of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s7of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s8of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s9of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s10of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s11of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s12of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s13of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s14of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s15of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s16of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s17of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s18of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s19of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s20of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s21of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s22of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s23of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s24of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s25of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s26of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s27of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s28of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s29of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s30of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s31of32, answer/2026-12-08_qwen2.5-72b_starts-all-v3-s32of32
- the papers' parts and groups (known, notsure, recalled, unknown) are Qwen3-32B's, from its Step 1 answers (the input files), not this model's
- intervals: {'n': 2000, 'seed': 42, 'level': 0.95, 'unit': 'author block'}
- written: {'papers': 9108, 'papers_asked': 9107, 'questions': 36426}
- experiment file: starts_choice/config/experiments/evaluate_starts_first16_v3_72b.yaml; code commit: ed5fded599b94ce9ef7856b6d29776c488558e3a

## Answers

| Columns | Meaning |
|---|---|
| `greedy_*` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from) |
| `once_*` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall) |
| `method_*` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer) |
| `probable_*` | beside the method: the same mean by the number with the highest probability as a whole |

## Tables

`papers.csv`:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `part` | its part of split v3 (build, tune, test) |
| `group` | its group in the split (known, notsure, recalled, unknown) |
| `citation_bin` | its citation bin (the dataset's) |
| `band` | its citation band: <=32, 33-512 or >512 citations (BANDS) |
| `block_id` | its author block in the split (the unit the intervals resample) |
| `n_options` | the paper's options (lists run) |
| `orders` | the orders its question was asked in (0: not asked) |
| `options_written` | the option the model chose in each order (the number it wrote), in the orders' order, separated by spaces (-: the answer is no number of the question) |
| `options_probable` | the option behind the most probable number in each order |
| `true_share` | the share of the paper's orders whose chosen answer (as written) names a true author: the chance that the method's answer names one when the question is asked once (a paper not asked: 1 or 0 by its one answer) |
| `greedy_m` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from): true authors named (M: identities matched at levels L1-L4) |
| `greedy_m_strict` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from): true authors named at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `greedy_h` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from): made-up names (H: names written that match no true author) |
| `greedy_names` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from): names written |
| `greedy_coverage` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from): M / (M + U), U = true authors not named: the share of the true authors named (Coverage; read it with H) |
| `greedy_recall` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from): 1 - HR2 = M / (M + U + H): the prior work's recall accuracy |
| `once_m` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall): true authors named (M: identities matched at levels L1-L4) |
| `once_m_strict` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall): true authors named at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `once_h` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall): made-up names (H: names written that match no true author) |
| `once_names` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall): names written |
| `once_coverage` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall): M / (M + U), U = true authors not named: the share of the true authors named (Coverage; read it with H) |
| `once_recall` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall): 1 - HR2 = M / (M + U + H): the prior work's recall accuracy |
| `method_m` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer): true authors named (M: identities matched at levels L1-L4) |
| `method_m_strict` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer): true authors named at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `method_h` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer): made-up names (H: names written that match no true author) |
| `method_names` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer): names written |
| `method_coverage` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer): M / (M + U), U = true authors not named: the share of the true authors named (Coverage; read it with H) |
| `method_recall` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer): 1 - HR2 = M / (M + U + H): the prior work's recall accuracy |
| `probable_m` | beside the method: the same mean by the number with the highest probability as a whole: true authors named (M: identities matched at levels L1-L4) |
| `probable_m_strict` | beside the method: the same mean by the number with the highest probability as a whole: true authors named at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `probable_h` | beside the method: the same mean by the number with the highest probability as a whole: made-up names (H: names written that match no true author) |
| `probable_names` | beside the method: the same mean by the number with the highest probability as a whole: names written |
| `probable_coverage` | beside the method: the same mean by the number with the highest probability as a whole: M / (M + U), U = true authors not named: the share of the true authors named (Coverage; read it with H) |
| `probable_recall` | beside the method: the same mean by the number with the highest probability as a whole: 1 - HR2 = M / (M + U + H): the prior work's recall accuracy |
| `d_m` | method minus greedy, m |
| `d_m_strict` | method minus greedy, m_strict |
| `d_h` | method minus greedy, h |
| `d_names` | method minus greedy, names |
| `d_coverage` | method minus greedy, coverage |
| `d_recall` | method minus greedy, recall |
| `d_once_m` | method minus once, m |
| `d_once_m_strict` | method minus once, m_strict |
| `d_once_h` | method minus once, h |
| `d_once_names` | method minus once, names |
| `d_once_coverage` | method minus once, coverage |
| `d_once_recall` | method minus once, recall |

`summary.csv`:

| Column | Meaning |
|---|---|
| `part` | the papers' part, or all |
| `group` | the papers' group, or all |
| `band` | the papers' citation band, or all |
| `papers` | papers in the row |
| `greedy_m` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), m |
| `greedy_m_strict` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), m_strict |
| `greedy_h` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), h |
| `greedy_names` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), names |
| `greedy_coverage` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), coverage |
| `greedy_recall` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), recall |
| `once_m` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), m |
| `once_m_strict` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), m_strict |
| `once_h` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), h |
| `once_names` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), names |
| `once_coverage` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), coverage |
| `once_recall` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), recall |
| `method_m` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), m |
| `method_m_strict` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), m_strict |
| `method_h` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), h |
| `method_names` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), names |
| `method_coverage` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), coverage |
| `method_recall` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), recall |
| `probable_m` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, m |
| `probable_m_strict` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, m_strict |
| `probable_h` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, h |
| `probable_names` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, names |
| `probable_coverage` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, coverage |
| `probable_recall` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, recall |
| `d_m` | mean paired difference, method minus greedy, m |
| `d_m_low` | lower end of the 95% interval of d_m (percentile bootstrap over author blocks) |
| `d_m_high` | upper end of that interval |
| `d_m_strict` | mean paired difference, method minus greedy, m_strict |
| `d_m_strict_low` | lower end of the 95% interval of d_m_strict (percentile bootstrap over author blocks) |
| `d_m_strict_high` | upper end of that interval |
| `d_h` | mean paired difference, method minus greedy, h |
| `d_h_low` | lower end of the 95% interval of d_h (percentile bootstrap over author blocks) |
| `d_h_high` | upper end of that interval |
| `d_names` | mean paired difference, method minus greedy, names |
| `d_names_low` | lower end of the 95% interval of d_names (percentile bootstrap over author blocks) |
| `d_names_high` | upper end of that interval |
| `d_coverage` | mean paired difference, method minus greedy, coverage |
| `d_coverage_low` | lower end of the 95% interval of d_coverage (percentile bootstrap over author blocks) |
| `d_coverage_high` | upper end of that interval |
| `d_recall` | mean paired difference, method minus greedy, recall |
| `d_recall_low` | lower end of the 95% interval of d_recall (percentile bootstrap over author blocks) |
| `d_recall_high` | upper end of that interval |
| `d_once_m` | mean paired difference, method minus once, m |
| `d_once_m_low` | lower end of the 95% interval of d_once_m (percentile bootstrap over author blocks) |
| `d_once_m_high` | upper end of that interval |
| `d_once_m_strict` | mean paired difference, method minus once, m_strict |
| `d_once_m_strict_low` | lower end of the 95% interval of d_once_m_strict (percentile bootstrap over author blocks) |
| `d_once_m_strict_high` | upper end of that interval |
| `d_once_h` | mean paired difference, method minus once, h |
| `d_once_h_low` | lower end of the 95% interval of d_once_h (percentile bootstrap over author blocks) |
| `d_once_h_high` | upper end of that interval |
| `d_once_names` | mean paired difference, method minus once, names |
| `d_once_names_low` | lower end of the 95% interval of d_once_names (percentile bootstrap over author blocks) |
| `d_once_names_high` | upper end of that interval |
| `d_once_coverage` | mean paired difference, method minus once, coverage |
| `d_once_coverage_low` | lower end of the 95% interval of d_once_coverage (percentile bootstrap over author blocks) |
| `d_once_coverage_high` | upper end of that interval |
| `d_once_recall` | mean paired difference, method minus once, recall |
| `d_once_recall_low` | lower end of the 95% interval of d_once_recall (percentile bootstrap over author blocks) |
| `d_once_recall_high` | upper end of that interval |
| `greedy_m_total` | true authors the greedy answers name, summed over the papers |
| `method_m_total` | the method's true authors named, summed over the papers (a mean over orders a paper) |
| `greedy_any` | papers whose greedy answer names a true author |
| `method_any` | the papers' true_share summed: the expected number of papers whose answer names a true author when each is asked once (a mean over the orders, as every method column; not a union over the orders) |

`bins.csv`:

| Column | Meaning |
|---|---|
| `part` | the papers' part, or all |
| `group` | the papers' group, or all |
| `citation_bin` | the papers' citation bin (one of the dataset's 13) |
| `papers` | papers in the row |
| `greedy_m` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), m |
| `greedy_m_strict` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), m_strict |
| `greedy_h` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), h |
| `greedy_names` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), names |
| `greedy_coverage` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), coverage |
| `greedy_recall` | mean over the papers: the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from), recall |
| `once_m` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), m |
| `once_m_strict` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), m_strict |
| `once_h` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), h |
| `once_names` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), names |
| `once_coverage` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), coverage |
| `once_recall` | mean over the papers: the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall), recall |
| `method_m` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), m |
| `method_m_strict` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), m_strict |
| `method_h` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), h |
| `method_names` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), names |
| `method_coverage` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), coverage |
| `method_recall` | mean over the papers: the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer), recall |
| `probable_m` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, m |
| `probable_m_strict` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, m_strict |
| `probable_h` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, h |
| `probable_names` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, names |
| `probable_coverage` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, coverage |
| `probable_recall` | mean over the papers: beside the method: the same mean by the number with the highest probability as a whole, recall |
| `d_m` | mean paired difference, method minus greedy, m |
| `d_m_low` | lower end of the 95% interval of d_m (percentile bootstrap over author blocks) |
| `d_m_high` | upper end of that interval |
| `d_m_strict` | mean paired difference, method minus greedy, m_strict |
| `d_m_strict_low` | lower end of the 95% interval of d_m_strict (percentile bootstrap over author blocks) |
| `d_m_strict_high` | upper end of that interval |
| `d_h` | mean paired difference, method minus greedy, h |
| `d_h_low` | lower end of the 95% interval of d_h (percentile bootstrap over author blocks) |
| `d_h_high` | upper end of that interval |
| `d_names` | mean paired difference, method minus greedy, names |
| `d_names_low` | lower end of the 95% interval of d_names (percentile bootstrap over author blocks) |
| `d_names_high` | upper end of that interval |
| `d_coverage` | mean paired difference, method minus greedy, coverage |
| `d_coverage_low` | lower end of the 95% interval of d_coverage (percentile bootstrap over author blocks) |
| `d_coverage_high` | upper end of that interval |
| `d_recall` | mean paired difference, method minus greedy, recall |
| `d_recall_low` | lower end of the 95% interval of d_recall (percentile bootstrap over author blocks) |
| `d_recall_high` | upper end of that interval |
| `d_once_m` | mean paired difference, method minus once, m |
| `d_once_m_low` | lower end of the 95% interval of d_once_m (percentile bootstrap over author blocks) |
| `d_once_m_high` | upper end of that interval |
| `d_once_m_strict` | mean paired difference, method minus once, m_strict |
| `d_once_m_strict_low` | lower end of the 95% interval of d_once_m_strict (percentile bootstrap over author blocks) |
| `d_once_m_strict_high` | upper end of that interval |
| `d_once_h` | mean paired difference, method minus once, h |
| `d_once_h_low` | lower end of the 95% interval of d_once_h (percentile bootstrap over author blocks) |
| `d_once_h_high` | upper end of that interval |
| `d_once_names` | mean paired difference, method minus once, names |
| `d_once_names_low` | lower end of the 95% interval of d_once_names (percentile bootstrap over author blocks) |
| `d_once_names_high` | upper end of that interval |
| `d_once_coverage` | mean paired difference, method minus once, coverage |
| `d_once_coverage_low` | lower end of the 95% interval of d_once_coverage (percentile bootstrap over author blocks) |
| `d_once_coverage_high` | upper end of that interval |
| `d_once_recall` | mean paired difference, method minus once, recall |
| `d_once_recall_low` | lower end of the 95% interval of d_once_recall (percentile bootstrap over author blocks) |
| `d_once_recall_high` | upper end of that interval |
| `greedy_m_total` | true authors the greedy answers name, summed over the papers |
| `method_m_total` | the method's true authors named, summed over the papers (a mean over orders a paper) |
| `greedy_any` | papers whose greedy answer names a true author |
| `method_any` | the papers' true_share summed: the expected number of papers whose answer names a true author when each is asked once (a mean over the orders, as every method column; not a union over the orders) |

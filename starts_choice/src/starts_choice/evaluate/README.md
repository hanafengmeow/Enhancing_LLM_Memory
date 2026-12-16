# evaluate: step 5 of starts_choice (CPU)

The one step that reads the true authors. For every paper it scores what the method returns against the model's own
greedy answer, and sums the papers up per part of the split, group, citation band and each of the dataset's 13 citation bins,
with 95% intervals over author blocks. Nothing here feeds back into the method.

**What the method returns for a paper** (the user, 2026-12-01: "不同顺序的 recall 求平均", "模型选出来的答案的 recall
h"). The question is asked in up to 4 orders of the options. In each order the model's answer is the option behind the
number it wrote. Each of those answers is scored, and the paper's score is the mean over its orders: with 4 orders in
which the model chose options naming 2, 2, 0 and 0 true authors, the paper has M = 1. That is the expected score of
asking once with the options in a random order; the place of an option moves the model's choice (smoke test: 15 of 20
written numbers were 11 to 19), and each option stands once in each quarter of the numbers over the four orders, so
the mean takes the place out. Nothing combines the orders into one option (a vote would be another method, with four
questions an answer). An answer that is no number of the question counts as the empty answer.

| File | What |
|---|---|
| `pipeline.py` | `run_evaluate`: the experiment file, the choose runs and the lists run it reads, the check that they fit, the run record |
| `reading.py` | a stored question read into the option the model chose: the number it wrote, and beside it the number with the highest probability as a whole |
| `endpoints.py` | the panel of an answer against the true authors, the greedy answer with each name once, the paper's row |
| `tables.py` | the summary per part, group and citation band, the same per citation bin, the intervals |
| `results.py` | the tables, every column, the writer, the loaders, the run's README; and what a reader of the choose runs needs without the true authors: the method's answers of a paper (`method_answers`), each name once (`names_once`, `once`). analysis/ reads them here |

Reads: the input papers with their true authors and stored greedy answer, the complete choose runs
`<choose_tag>-s<i>of<shards>` (`choose.results.load_shards`), the one complete lists run tagged `lists_tag`, and, for
a model other than Qwen3-32B, that model's starts answer runs the lists run read (`answer.results.load_greedy`).

**The greedy answer compared with** is the run's model's own (2026-12-09; `pipeline.greedy_baseline`, recorded in
`run.json` as `settings.greedy_source`):

| Model | Greedy answer | `greedy_source` |
|---|---|---|
| Qwen3-32B (`answer.model_profile.INPUTS_MODEL`) | the input files' stored greedy answer (Step 1's), as before | `inputs` |
| any other model (Qwen2.5-72B, ...) | candidate 0 of the model's own starts answer runs, the runs named in the lists run's settings (`answer_tag`, `shards`, `answer_runs`): the most likely first token (rank 1) continued greedily, which is the greedy answer | the answer runs' references |

Example: for "Tree-structured proportional hazards regression modeling." the input files store Qwen3-32B's greedy
answer; Qwen2.5-72B's run compares its choice with Qwen2.5-72B's own candidate 0 of that paper instead, so
`d_m` is the gain over that model's own greedy answer. A candidate 0 whose start has another rank than 1 (the most
likely token was white space or a stop token) is not the greedy answer, and the run is refused. A run card written
before `greedy_source` existed is read as `inputs` (`pipeline.recorded`): those runs were all Qwen3-32B's.
Writes: `data/runs/evaluate/<date>_<model>_<tag>/` (`papers.csv`, `summary.csv`, `bins.csv`, `run.json`, `README.md`).

    python starts_choice/scripts/evaluate/run.py --exp evaluate_starts_all_v3.yaml

## The answers compared

| Columns | Meaning |
|---|---|
| `greedy_*` | the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it was read from) |
| `once_*` | the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall) |
| `method_*` | the method: the mean over the paper's orders of the answer the model chose in each order, the option behind the number it wrote (an answer that is no number of the question counts as the empty answer) |
| `probable_*` | beside the method: the same mean by the number with the highest probability as a whole |

Why `once`: an option shows each name once (lists step), and a greedy answer may hold a name several times
(1,085 of Qwen3-32B's 9,108 stored greedy answers, 11.9%: code review's count). Its repeated made-up names lower its Recall,
so the method's made-up names and Recall are compared fairly with the greedy answer taken the same way (`d_once_*`);
`d_*` is against the greedy answer as written. The true authors named are almost always the same in both; they differ
where a repeat itself was matched to a true author (2 of Qwen3-32B's 9,108 greedy answers).

## Metrics

- `m`: true authors named (M: identities matched at levels L1-L4)
- `m_strict`: true authors named at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough)
- `h`: made-up names (H: names written that match no true author)
- `names`: names written
- `coverage`: M / (M + U), U = true authors not named: the share of the true authors named (Coverage; read it with H)
- `recall`: 1 - HR2 = M / (M + U + H): the prior work's recall accuracy

Coverage is read with H next to it; Recall is the prior work's (docs/decisions.md, 2026-11-30). A difference is paired
over the papers of its row; its interval is a percentile bootstrap that resamples author blocks
(`shared_core.stats.paired.bootstrap_ci`, as CAA's and BiPO's test statistics).

`papers.csv`, one row per paper:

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

`summary.csv`, per part, group and citation band (each with a row "all"):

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

`bins.csv`, per part, group and citation bin (the dataset's 13, in order): the columns of `summary.csv` with
`citation_bin` in the place of `band`.

| Column | Meaning |
|---|---|
| `citation_bin` | the papers' citation bin (one of the dataset's 13) |

## Refusals

An experiment file with a key missing or unknown or a value out of range; choose runs that do not fit (a shard
missing or incomplete; of two complete runs of a shard the earlier is read; other papers than its share); no complete lists run of the tag, or two; choose runs that
of other input files (their sha256) or about another lists run; a question that shows another set of options than the
paper's; a paper with two options or more and no question; for a model other than Qwen3-32B, answer runs that do not
give its greedy answer (another pool than starts, a paper without candidate 0, a candidate 0 whose start has another
rank than 1), other answer runs than the lists run read, or answer runs of other input files (their sha256); a run
folder holding other settings. All before anything is written.

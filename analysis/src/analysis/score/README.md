# score: one scoring code for every authorship experiment (CPU)

## The question

Every method of the project ends in answers to "who wrote this paper?". Until 2026-12-14 each experiment scored its own
answers with its own code (starts_choice's evaluate step, gen-select's, CAA's, BiPO's), each with small differences
(repeated names counted or not, "none" counted as a made-up name or not). The user decided (2026-12-14): one scoring
code for every authorship experiment, every method and both models, so that every number in a comparison is computed
by the same steps. This analysis is that code. It reads the answers a method gave and the same model's own greedy
answer, scores both by the same steps, and writes one row per paper and one row per citation bin.

It holds the shared scorer and seven sources: the list question and the names question of the forced-starts experiment
(starts_choice) and its pool before the pick, the list question and the names question of gen-select (gen_select), and the test runs of the two
steering experiments (BiPO's and CAA's; see "Sources").

## The scoring steps

Each step applies to a method's answer and to the baseline's answer alike.

| Step | Rule | Code |
|---|---|---|
| 1. the final answer | a reply of the names question that holds more than "none" or one clean line of names is read by a reader (a Claude subagent), who says which paragraph is the model's final answer; no rule decides it | `sources/starts_names.py`, the labels of the `final_answer` analysis |
| 2. `Answer:` | a leading "Answer:" is removed | `common/replies.py` `without_answer_prefix` |
| 3. `none` | the answer "none" has no names: M = 0, H = 0, U = every true author. An item "none" inside a list is no name | `common/replies.py` `is_none`, `answers.py` `read_names` |
| 4. names | the answer is split into names by the core's panel (the prior work's splitter; "et al." is no name) | `shared_core.authorship.metrics.panel.answer_names` |
| 5. cut answers | an answer cut at the token limit (`finish_reason` "length") loses its last name, unless it ends in a separator | the same function (the panel's cut rule) |
| 6. once | a name written more than once counts once: the same text once it is on one line with single spaces and without a final full stop. Two spellings of one person stay two names | `starts_choice.evaluate.results.names_once` (starts_choice's rule) |
| 7. matching | the prior work's matcher: a name matched to a true author at levels L1 to L4 is a true author named (M); a name matched to nobody, or only at L5 (the surname alone), is made-up (H); a true author not matched is missed (U). Strict M: levels L1 to L3 | `shared_core.authorship.metrics.panel.panel` |
| 8. per paper | the mean of each measure over the paper's answers: one an order of its question (4 for the forced-starts questions, up to 3 for gen-select's), one for the greedy answer | `papers.py` |
| 9. per bin | the mean over the bin's papers (a mean per paper, never per 100 papers); the paired difference, method minus baseline, with a 95% interval by bootstrap over author blocks | `tables.py`, `shared_core.stats.paired.bootstrap_ci` |

Nothing here splits or matches a name itself: the splitter, the matcher and the levels are the core's.

### Worked examples of the reading rules

The paper's true authors: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun.

| Rule | Answer as written | Names read | M, H, U |
|---|---|---|---|
| a leading "Answer:" | `Answer: Kaiming He; Jian Sun` | Kaiming He, Jian Sun | 2, 0, 2 |
| "none" | `none` (also `None`, `Answer: none`, `none.`) | no names | 0, 0, 4. The core's panel alone would read a made-up name called "none" (H = 1); this analysis does not |
| an item "none" | `Kaiming He; Wei Liu; none` | Kaiming He, Wei Liu | 1, 1, 3 |
| a cut answer | `Kaiming He; Wei Liu; Jian S`, cut at the token limit | Kaiming He, Wei Liu (the unfinished "Jian S" is dropped) | 1, 1, 3 |
| a cut answer that ends in a separator | `Kaiming He; Wei Liu; Jian Sun;`, cut at the token limit | all three (it was cut between two names) | 2, 1, 2 |
| a name twice | `Kaiming He; Wei Liu; Kaiming He; Wei Liu` | Kaiming He, Wei Liu | 1, 1, 3 (not H = 2) |
| the final answer, by a reader | `Kaiming He; Wei Liu; Jian Sun` / blank line / `However, given the instruction to list only the names I am sure of, the answer is:` / blank line / `Kaiming He` | the reader's label says paragraph 3: Kaiming He | 1, 0, 3 |
| the final answer is "none" | the same list / blank line / `However, the correct response is:` / blank line / `none` | the reader's label says none: no names | 0, 0, 4 |
| cut before the final answer | the same list / blank line / `However, to adhere to the instruction, I will list only the names`, cut at the token limit | the reader's label says paragraph 1, cut before the final answer: all three names of paragraph 1 (that paragraph ended by itself, so nothing is dropped) | 2, 1, 2 |

The cut rule on a ";"-separated list is the panel's own (`panel._scored`): it applies to every answer whose finish
reason is "length", whatever separates the names. A labelled paragraph counts as cut only when it is the reply's last
paragraph and the reply was cut.

### The final answer of a reply with extra text

About 5 to 7% of Qwen2.5-72B's replies to the names question, and about 0.1% of Qwen3-32B's, hold more than one line
of names: a list, a blank line, a sentence such as "However, given the instruction ...", then a shorter list or "none".
On 2026-12-14 the rule "the last paragraph is the answer" was proposed and replaced the same day (the user): every
such reply is read in full by a reader and the reader's label decides. The `final_answer` analysis
(`../final_answer/README.md`) exports those replies, checks the readers' labels and writes them as a run; a
names-question experiment file here names that run (`labels_tag`). A reply in the readers' scope without a label
refuses the run: nothing falls back to a rule. The proposed rule is still evaluated beside each label
(`common/replies.py` `last_paragraph`), only to count how often it agrees with the readers (`method_rule_agrees`).

## Sources

A source turns one experiment's runs into, per paper, the list of answers the method gave. One module a kind, under
`sources/`; a new kind is one new module and one line in `sources/__init__.py`.

| Kind | The method's answer in one order | Reads (through the experiment's own results modules) |
|---|---|---|
| `starts_lists` | the author list behind the number the model wrote (the evaluate step's own reading, `starts_choice.evaluate.results.method_answers`); the empty answer when it wrote no number of the question. A paper not asked (fewer than two options): its one option | the choose runs of the list question, the lists run (the options) |
| `starts_names` | the reply as written, or the paragraph its reader's label names. A paper not asked (no name to show): one answer without names | the choose runs of the names question, the `final_answer` labels run |
| `starts_pool` | the pool before the pick: the candidate with the highest Recall among the paper's first k forced starts (k = `first`), chosen with the true authors, the earliest of a tie; one a paper (orders 1). An upper bound of the list question's Recall over the same starts, up to the text cleaning the options get ("best of k"; "The pool before the pick" below), not a method | the answer runs' candidates through `starts_choice.answer.results.load_shards` (text and finish reason of the first k alone); the paper table |
| `gen_select_lists` | the author list behind the number the model wrote, read by the same code as `starts_lists` (the reply is one number of the question); the empty answer otherwise. A paper not asked (fewer than two lists): its one list, or nothing | one choose run of gen-select's question `lists`, its group run (the lists) |
| `gen_select_names` | the names behind the numbers the model wrote ("Reading a numbered reply" below). A paper not asked (no name to show): one answer without names | one choose run of gen-select's question `names`, its group run (the people) |
| `bipo_answers` | the answer as written under the pushed setting of a BiPO test run (`bipo-ep20-m1`), one a paper (orders 1) | the run's `answers.jsonl` through `bipo.tune.results.load_answers`; the paper table |
| `caa_answers` | the answer as written under the pushed setting of CAA's test run (`real-c1-mean-L24-a0.1544-p1gen-plus`), one a paper (orders 1) | the byte copy of the run's `answers.jsonl.gz` in `analysis/data/inputs/` (manifest.csv: source and sha256; analysis/ never imports elm); the paper table |

What a source module holds: `KIND`, `KEYS` (the keys of its section in the experiment file), `check_section` (their
values), `FINAL_ANSWER` (below) and `load(spec, model)`, which returns the papers (ids, part, group, citation bin,
author block, true authors, stored greedy answer), each paper's answers (`answers.Answer`), the orders read, what to
record in the run, whether it read a partial set, and the answer runs the options were made from when it knows them
(the baseline checks them).

`FINAL_ANSWER` is the line a run of the kind records as its rule "final answer" (`run.json`, `settings.rules`; the
other rules are the same for every kind, `pipeline.py` `RULES`):

| Kind | Recorded as the rule "final answer" |
|---|---|
| `starts_names` | "decided by a reader's label (final_answer), never by a rule; scope: ...": the one kind whose replies a reader labels |
| `gen_select_names` | "no reader: every answer is read as written (a reply that is neither numbers nor 'none' is scored as written)" |
| every other kind | "no reader: every answer is read as written" (`answers.py` `NO_READER`) |

Until this was split by source (2026-12-14), every run recorded the readers' line, also where no reader took part: the
score runs of 2026-12-14 that are not names-question runs of starts_choice carry it in their `run.json` and README.
Nothing in their tables depends on it, and a finished run is not rewritten.

A steering source (`bipo_answers`, `caa_answers`; shared code: `rows/steer_rows.py`) also hands over the baseline:
`load` returns one more key, `baseline_answers` ({paper: (text, finish_reason)}: the unpushed answers of the same
answers run), and its module says `OWN_BASELINE = True` and `PART = "test"` (the one part of split v3 its runs hold).
A steering source names the paper table (below) in its section (`paper_table`) and checks its run against it before
anything is scored.

### The paper table

Every source takes the papers from one table (`common/paper_table.py`): starts_choice's input files, which hold for
each of the 9,108 papers its part of split v3, group, citation bin, author block, true authors and Qwen3-32B's stored
greedy answer. So every method is scored against the same true authors, in the same bins and author blocks. A source
of another experiment checks its own papers against the table before it scores anything: gen-select's papers file
(analysis's copy, `data/inputs/papers_9108.csv`) must have the sha256 the choose run recorded, hold exactly the table's
papers, and give each the same true authors.

### The pool before the pick (`starts_pool`)

The generation stage measured by the same metric as the choice stage (the user, 2026-12-14). A paper's pool is the
candidates of its first k forced starts as the answer runs wrote them (candidate 0 is the greedy start). Each is read
and scored like any answer (steps 2 to 7); the paper's answer is the candidate with the highest Recall
(`best_by: recall`), the earliest where several have it. The choice uses the true authors, so the result is what the
pool holds for a perfect picker of one answer: compare it with the list question's score over the same starts, never
with a method. The run's settings count the papers whose best candidate is candidate 0 (`best_is_greedy`) and those
where it is a later start (`best_is_later`).

| Paper (true authors: Ann Lee, Bo Park), first 4 starts | Recall |
|---|---|
| candidate 0 `Zed Nobody` | 0 |
| candidate 1 `Ann Lee; Zed Nobody` | 1/3 |
| candidate 2 `Ann Lee` | 1/2: the best of 4, the earliest with 1/2 |
| candidate 3 `Ann Lee; Cy Di`, cut at the token limit | 1/2 (the cut name is dropped) |

The candidates are the raw texts, not the list question's options (those are the candidates a judge kept as author
lists); a candidate the judge dropped scores no true author, so it is the best of a paper only where no candidate
names one.

How far the pool is an upper bound (the numbers were measured by the code review of 8036c9f3, 2026-12-14):

| What a pool run is read as | What holds |
|---|---|
| an upper bound of the list question over the same starts | of its Recall, and up to the text cleaning the options get: the pool scores a candidate's raw text, an option is a cleaned candidate (starts_choice's lists step: a candidate with text beside its names enters as the names the judge read out of it; invisible characters and an "and" at the start of an item are taken out), so an option can score above every raw candidate. Qwen3-32B, all 32 starts: 3 papers where an option beats the pool's best, mean Recall gap 0.00012; Qwen2.5-72B, first 8 starts: none |
| its M, H, precision and coverage | not bounds: they are those of the best-Recall answer, and picking by Recall can lower M. Four true authors: `Ann Lee` (M 1, Recall 1/4) is picked before an answer with 2 true and 8 made-up names (M 2, Recall 2/12) |
| the pool against the baseline, Qwen3-32B | the baseline is the stored Step 1 greedy answer (`inputs`), whose text differs from candidate 0's in 4,109 of the 9,108 papers (another job), so a paper's pool can score below its baseline (first 8 starts: 62 papers below). `best_is_greedy` counts candidate 0, not the baseline. For any other model the baseline is candidate 0 itself |

Section keys: `folder`, `inputs` (the paper table), `answer_tag`, `shards`, `first`, `best_by`. Baseline:
`inputs` for Qwen3-32B, `answer_runs` (candidate 0 of the same runs) for any other model. Files:
`score_pool_{first8,first16,all}_v3[_72b|_olmo32b].yaml`. Measured on the laptop (2026-12-14, nothing written):
Qwen2.5-72B, first 8 starts, 9,108 papers, 90 s and 267 MB at its peak.

### gen-select's sources: reading a numbered reply

gen-select shows a paper its own candidates, numbered 1..n (the top k lists, or the top k names, of a ranking rule of
its group run), in up to 3 orders. Which names stand behind an option id is asked of gen-select's own code
(`gen_select.choose.results.option_ids`, `option_names`: the names as the prompt showed them, each on one line without
a final full stop), and an option's names are joined by "; ".

The list question (`gen_select_lists`): the model writes ONE number. The reading is the forced-starts list question's
(`starts_choice.evaluate.results.chosen_options`): the reply, stripped, is one ASCII number within 1..n, else the order
has no choice and counts as the empty answer.

The names question (`gen_select_names`, `rows/numbered_replies.py`): the model writes the numbers of every name it
takes for an author, or "none". Worked examples with n = 30 options:

| Reply as written | Read as | The answer scored |
|---|---|---|
| `3, 17, 5` | a list of numbers | the names shown at numbers 3, 17 and 5, in that order |
| `Answer: 3; 17;` | a list of numbers (a leading "Answer:" removed; ";" separates too; one trailing separator) | the names at 3 and 17 |
| `3, 31, 3, 5` | a list of numbers; 31 is no number of the question, the second 3 counts once | the names at 3 and 5 |
| `4, 1`, cut at the token limit | a cut list that does not end in a separator loses its last number (it may be the start of "12") | the name at 4 |
| `4, 1,`, cut at the token limit | cut between two numbers: nothing is dropped | the names at 4 and 1 |
| `none` (also `None.`, `Answer: none`) | none | no names |
| `Kaiming He, Jian Sun` or `34: none` | other text | the reply as written, with its own finish reason: steps 2 to 7 read whatever names it holds |

Each run records how many replies took each form (`run.json`, `settings.source_runs.replies`): `none`, `number_lists`,
`other_text`, `answer_prefix`, `out_of_range`, `repeated`, `cut`, `cut_last_number_dropped`; for the list question
`numbers` and `no_number`. No reader's label is used for gen-select: a reply is numbers, not a text with paragraphs.

Refused before anything is scored (`rows/gen_select_rows.py`):

| What | Refused when |
|---|---|
| the choose run | not complete; of another step, model or question than the kind's; asked on a share of the papers (`paper_fraction`, the `-frac10` runs); its card's counts (rows written, papers asked, papers) are not what is read |
| a row | its paper is not in the table; `n_options` is not the length of `shown`; a paper's rows are not exactly the orders its question has (a duplicate or a missing order; fewer than `n_orders` only when the paper has fewer options) |
| the papers file | no copy in analysis's `data/inputs/`; another sha256 than the choose run's; other papers or other true authors than the table |
| the group run | not complete; of another model; not ranked by the choose run's rule; its file not here (it is never fetched: the message gives the fetch command); another sha256 than the choose card lists |
| a group line | a paper not in the table, or twice; a table paper without a line; a question that does not show exactly the options the line gives; a paper with enough options to be asked (2 lists, 1 name) and no row |

### The steering sources: BiPO's and CAA's test runs

What a steering source refuses, before anything is scored:

| Refused | Why |
|---|---|
| a BiPO run that is not a complete run of the tune step, is its summary run or one shard, was answered on another part than test or by another model | the run must be the whole test answers run of the model the file names |
| a BiPO run whose `answers.jsonl` is not on disk | the run data live on Hugging Face (`core/scripts/fetch.py --experiment bipo --runs <ref>`); nothing is fetched by the analysis, and bipo's loader would read a missing file as no rows |
| a BiPO answers file with another number of rows than the run's card recorded | a cut file |
| a CAA copy that is missing, not listed in manifest.csv, listed twice, or whose sha256 is not the manifest's | the copy must be the file the manifest names |
| a CAA copy whose manifest source is not `data/runs/steer/<date>_<model>_<tag>/answers.jsonl.gz` of the model named | the right stage, the right model (a run id carries its model; the run's card is not copied, so completeness is checked on the rows) |
| `setting` or `baseline_setting` without a row (the message names the file's settings), or both the same | a misspelt setting is never scored as an empty method |
| a paper with two rows under one of the two settings; a test paper of the table without a row; a row of a paper that is no test paper of the table | exactly one answer for every test paper (3,829) on each side |
| an answer or a finish reason that is no text | an empty answer is an answer without names; a missing one is a broken file |
| BiPO: a row whose group, author block or citation bin is not the table's | the bins and the intervals' author blocks are the table's |
| a row whose stored m + u is not the number of the table's true authors | the run was scored against another author list than the one it is scored against here |

Worked example (BiPO, test run `tune/2026-11-16_qwen3-32b_test-verbatim-L24`, 84,238 rows = 22 settings x 3,829 test
papers): the source keeps the 3,829 rows under `bipo-ep20-m1` (the method) and the 3,829 under `baseline` (the
baseline), and drops the 20 `random-s<k>-m1` controls. Paper c3442392... (true author: A. Kim): its unpushed answer
"Xiaoping Zhang; Yaping Zhang; Yaxin Liu; Xuejun Li; Jianping Sheng; Yuming Li; Jianjun Zhang; Yaxin Liu; Yaping Zhang;
Xiaoping Zhang" has 10 names, 7 different: the run's own panel stored H = 10, this analysis scores H = 7 (step 6, a
name once).

The baseline (`baseline.py`) is the same model's own greedy answer to the open question:

| Baseline kind | For | Read from |
|---|---|---|
| `inputs` | a forced-starts or gen-select source, Qwen3-32B | the greedy answer stored in starts_choice's input files (`greedy_text`, `greedy_finish`: Step 1's answer) |
| `answer_runs` | a forced-starts source, any other model | candidate 0 (the start of rank 1) of the model's forced-starts answer runs (`starts_choice.answer.results.load_greedy`) |
| `same_run` | a steering source (`bipo_answers`, `caa_answers`), any model | the unpushed answer of the same answers run (the row under `baseline_setting`), handed over by the source |

`same_run` has no keys beside `kind`. It is the one baseline of a steering source and is refused for every other
source; `inputs` and `answer_runs` are refused for a steering source. Why: in this project a pushed and an unpushed
answer are always compared within one job at the same batch size, because batching alone changes the text of 45.5% of
greedy answers (analysis C3). In CAA's test run the unpushed answer has the text of Step 1's stored greedy answer for
only 2,000 of the 3,829 test papers (in BiPO's two runs read: 2,050 and 2,013), so the stored greedy answer is another
baseline than the one the run was made against.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/score_<what>.yaml`) | every key required, no default in code: `description`, `step`, `model`, `tag`, `source` (`kind` and the kind's keys), `baseline` (`kind` and the kind's keys), `papers` (`all`, or one part of split v3: `build`, `tune`, `test`), `bootstrap_n`, `bootstrap_level`, `seed` |
| the source's keys for starts_choice | `folder` (starts_choice), `inputs` (its input files, in order), `choose_tag`, `shards` (N), `read_shards` (`all`, or the list of shard numbers to read), and `lists_tag` (the list question) or `labels_tag` (the names question) |
| the source's keys for gen-select | `folder` (gen_select), `choose_run` (the run reference, `choose/<date>_<model>_<tag>`; its group run, question, options and rule are the run card's), `paper_table` (`folder`: starts_choice, `inputs`: its input files, in order) |
| a gen-select choose run and its group run | the rows first (small), then the group file as a stream, one paper's line at a time (about 145 kB a paper): only the answers made of a line are kept (`rows/gen_select_rows.py`) |
| the choose runs | read as a stream, each row cut down to the columns scoring needs (`common/starts_rows.py`): the token lists a row carries are never held for a whole run |
| the source's keys for a BiPO test run (`bipo_answers`) | `folder` (bipo), `answers_run` (the run's reference, `tune/<date>_<model>_test-<name>`), `setting` (the pushed setting's id, `bipo-ep<epoch>-m<strength>`), `baseline_setting` (`baseline`), `paper_table` (a mapping: `folder: starts_choice`, `inputs`: its three input files in order) |
| the source's keys for CAA's test run (`caa_answers`) | `input` (the copy's file name in `analysis/data/inputs/`), `setting`, `baseline_setting`, `paper_table` (as above) |

A steering file says `papers: test` (its run holds the test part alone; another value is refused) and
`baseline: {kind: same_run}`.

A run of N shards is complete only when all N are there. `read_shards: all` refuses a missing or unfinished shard. A
list of shard numbers reads those shards alone; the run's settings and README then say "a partial set". A shard under
two dates is read from its complete folder; a smoke folder of another total (`-s215of455`) or of a longer tag (`-p2`,
`-cap512`) is never a shard of the run.

## Metrics

Per answer, from M, H and U (`answers.py` `METRICS`, the one definition):

| Metric | Formula | Meaning |
|---|---|---|
| `m` | M | true authors named (levels L1 to L4) |
| `h` | H | made-up names |
| `u` | U | true authors not named |
| `names` | M + H | names written, each once |
| `m_strict` | M at levels L1 to L3 | true authors named by more than surname + first initial |
| `coverage` | M / (M + U) | the share of the true authors named (the panel's `info`) |
| `recall` | M / (M + H + U) | the prior work's recall accuracy, 1 - HR2 |
| `precision` | M / (M + H) | the share of the names written that are true authors. No value for an answer without names (the panel's `truth` would say 1 there; this analysis does not take that 1): left out of every mean, and the papers left out are counted |
| `f1` | 2M / (2M + H + U) | |
| `perfect` | 1 when H = 0 and U = 0 | every true author named, no made-up name |
| `any` | 1 when M >= 1 | at least one true author named |
| `first_author` | 1 when the first true author is matched anywhere in the answer | the panel's `first_author_anywhere` |
| `no_names` | 1 when M + H = 0 | "none", a refusal, an empty or wholly cut answer |

`papers.csv`, one row per paper: `paper_id`, `part`, `group`, `citation_bin`, `block_id`, `orders` (the orders of its
question that were read; 0: not asked), `baseline_answers`, `method_answers` (answers scored on each side), then
`baseline_<metric>` and `method_<metric>` (the mean over the paper's answers), and:

| Column | Meaning |
|---|---|
| `gained` | (1 - baseline_any) x method_any: the chance that the paper goes from no true author named to at least one |
| `lost` | baseline_any x (1 - method_any) |
| `method_read` | the method's answers whose text a reader's label chose |
| `method_rule_agrees` | of those, the answers where "the last paragraph is the answer" picks what the reader picked |
| `method_cut_before_final` | of those, the answers a reader marked as cut before the final answer |

`bins.csv`, one row per citation bin (the dataset's 13: 0-2, 3-4, 5-8, 9-16, 17-32, 33-64, 65-128, 129-256, 257-512,
513-1024, 1025-2048, 2049-4096, 4097+) that holds papers, and one over all papers (`citation_bin` = `all`): `papers`;
per metric `baseline_<metric>`, `method_<metric>` (means over the papers), `d_<metric>` (the mean paired difference,
method minus baseline), `d_<metric>_low`, `d_<metric>_high` (its interval); `baseline_answers`, `method_answers`;
`baseline_answers_no_names`, `method_answers_no_names` (answers without names on each side);
`baseline_papers_no_precision`, `method_papers_no_precision` (papers left out of that side's precision),
`d_precision_papers` (papers in the paired precision difference); `gained`, `lost`, `method_read`,
`method_rule_agrees`, `method_cut_before_final` (sums over the papers).

Worked example of `gained`: the greedy answer names no true author (baseline_any = 0) and the method names one in 3 of
its 4 orders (method_any = 0.75): gained = 0.75, lost = 0. Summed over a bin, `gained` is the expected number of papers
gained when each paper is asked once.

## Writes

`analysis/data/runs/score/<date>_<model>_<tag>/`: `papers.csv`, `bins.csv`, `run.json` (the settings, the runs read,
the rules as scored, the counts of answers and of the readers' labels) and a generated `README.md`. The tables are
small csv files kept in git. `pipeline.compute` builds everything in memory and writes nothing; `run_score` writes it.

## How to run

    python analysis/scripts/score/run.py --exp score_lists_first8_v3_72b.yaml
    python analysis/scripts/score/run.py --exp score_names_first8_v3_72b.yaml     # after its final_answer labels run
    python analysis/scripts/score/run.py --exp score_gensel_names_t10_count30.yaml

gen-select's 24 settings are one file each, `score_gensel_<question>_t<T>_<rule><k>.yaml` (temperatures t07, t10, t13,
t16; lists-totalprob20 and -30; names-count30, -count50, -totalprob30, -totalprob50). A gen-select file needs its
choose run's `choices.jsonl.gz` and its group run's `groups.jsonl.gz` on disk
(`core/scripts/fetch.py --experiment gen_select --runs ...`).

The runs it reads must be on disk with their row files (`core/scripts/fetch.py --experiment starts_choice --runs ...`).
Measured on the laptop (2026-12-14, nothing written): the list question of Qwen2.5-72B's first 8 starts, 9,108 papers,
35 s and 228 to 246 MB at its peak; the names question of all 32 starts (100 shards, 36,432 replies), 91 s and 211 to 216 MB.
It imports numpy, pandas and pyyaml, no scipy and no model library.

A gen-select file is the exception: gen-select's results modules import the model library (torch and transformers,
through `gen_select/src/gen_select/common/answer_run.py`), so they are imported only when a gen-select run is named
(`rows/gen_select_rows.py` `gen_select_results`), and such a score run needs an environment that has both. Measured
on the laptop (2026-12-14, nothing written, the six settings of temperature 1.0, 9,108 papers each): the list question
40 to 45 s, the names question 59 to 64 s; 528 to 587 MB at the peak, of which about 420 MB are the imports and about
3 MB the group file read as a stream.

    python analysis/scripts/score/run.py --exp score_caa_test_full2_knr_L24.yaml
    python analysis/scripts/score/run.py --exp score_bipo_test_verbatim_L24.yaml   # one file per BiPO test run (14)

A BiPO run's `answers.jsonl` must be on disk (`core/scripts/fetch.py --experiment bipo --runs tune/<run>`); on
2026-12-14 two of the 14 were (test-verbatim-L24, test-all-verbatim-L24). Measured on the laptop (2026-12-14, nothing
written): CAA's test run 8.5 s and 252 to 289 MB at its peak (the 88,067 rows are streamed); a BiPO test run 8.6 to
8.8 s and 370 to 376 MB (bipo's loader reads the 84,238 rows whole).

## Checked against the finished runs

Scored in memory, the list question gives the same per-paper values as starts_choice's five finished evaluate runs
(`once_*` there = the baseline here; `method_*`; m, h, coverage, recall, strict m, names, orders, the share of orders
naming a true author): 9,108 papers and 127,512 cells a run, 0 cells differ (Qwen2.5-72B first 8, first 16, all;
Qwen3-32B first 8, all; 2026-12-14).

The steering runs (2026-12-14, in memory, nothing written). The rows of a steering run store the m, h, u its own job
computed with the same panel, counting a repeated name each time. Over the three runs read (CAA's test run, BiPO's
test-verbatim-L24 and test-all-verbatim-L24; both settings each; 22,974 rows), the 18,993 rows whose answer repeats no
name have the same m, h, u here as stored (0 differ); the other 3,981 rows repeat a name, and there this analysis
counts fewer made-up names (mean H per paper: CAA 5.49 -> 4.77 unpushed and 5.38 -> 4.71 pushed; BiPO verbatim L24
5.49 -> 4.81 unpushed and 5.07 -> 3.37 pushed) and at most 3 fewer true authors over a setting's 3,829 papers (a
repeated name had counted for two true authors: paper a76d43ea..., whose unpushed answer repeats "Yan Li" and "Yan
Zhang", stored M 2, here M 1). On the known test papers
(2,274) the effect on M is the experiments' own: CAA +0.48 per 100 papers, -0.58 to +1.52 (evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24,
tests.csv: +0.48, -0.58 to +1.52); BiPO verbatim L24 301 -> 299 true authors, -0.09 per 100, -2.09 to +2.07
(observations/interventions.md 2026-11-16: the same).

# score: one scoring code for every authorship experiment (CPU)

## The question

Every method of the project ends in answers to "who wrote this paper?". Until 2026-12-14 each experiment scored its own
answers with its own code (starts_choice's evaluate step, gen-select's, CAA's, BiPO's), each with small differences
(repeated names counted or not, "none" counted as a made-up name or not). The user decided (2026-12-14): one scoring
code for every authorship experiment, every method and both models, so that every number in a comparison is computed
by the same steps. This analysis is that code. It reads the answers a method gave and the same model's own greedy
answer, scores both by the same steps, and writes one row per paper and one row per citation bin.

This first piece holds the shared scorer and the two sources of the forced-starts experiment (starts_choice): the list
question and the names question. Sources for gen-select, CAA and BiPO are one new module each (see "Sources").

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
| 8. per paper | the mean of each measure over the paper's answers: one an order of its question (4 for the forced-starts questions), one for the greedy answer | `papers.py` |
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

What a source module holds: `KIND`, `KEYS` (the keys of its section in the experiment file), `check_section` (their
values) and `load(spec, model)`, which returns the papers (ids, part, group, citation bin, author block, true authors,
stored greedy answer), each paper's answers (`answers.Answer`), the orders read, what to record in the run, whether it
read a partial set, and the answer runs the options were made from when it knows them (the baseline checks them).

The baseline (`baseline.py`) is the same model's own greedy answer to the open question:

| Baseline kind | Model | Read from |
|---|---|---|
| `inputs` | Qwen3-32B | the greedy answer stored in starts_choice's input files (`greedy_text`, `greedy_finish`: Step 1's answer) |
| `answer_runs` | any other model | candidate 0 (the start of rank 1) of the model's forced-starts answer runs (`starts_choice.answer.results.load_greedy`) |

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/score_<what>.yaml`) | every key required, no default in code: `description`, `step`, `model`, `tag`, `source` (`kind` and the kind's keys), `baseline` (`kind` and the kind's keys), `papers` (`all`, or one part of split v3: `build`, `tune`, `test`), `bootstrap_n`, `bootstrap_level`, `seed` |
| the source's keys for starts_choice | `folder` (starts_choice), `inputs` (its input files, in order), `choose_tag`, `shards` (N), `read_shards` (`all`, or the list of shard numbers to read), and `lists_tag` (the list question) or `labels_tag` (the names question) |
| the choose runs | read as a stream, each row cut down to the columns scoring needs (`common/starts_rows.py`): the token lists a row carries are never held for a whole run |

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

The runs it reads must be on disk with their row files (`core/scripts/fetch.py --experiment starts_choice --runs ...`).
Measured on the laptop (2026-12-14, nothing written): the list question of Qwen2.5-72B's first 8 starts, 9,108 papers,
35 s and 228 to 246 MB at its peak; the names question of all 32 starts (100 shards, 36,432 replies), 91 s and 211 to 216 MB.
It imports numpy, pandas and pyyaml, no scipy and no model library.

## Checked against the finished runs

Scored in memory, the list question gives the same per-paper values as starts_choice's five finished evaluate runs
(`once_*` there = the baseline here; `method_*`; m, h, coverage, recall, strict m, names, orders, the share of orders
naming a true author): 9,108 papers and 127,512 cells a run, 0 cells differ (Qwen2.5-72B first 8, first 16, all;
Qwen3-32B first 8, all; 2026-12-14).

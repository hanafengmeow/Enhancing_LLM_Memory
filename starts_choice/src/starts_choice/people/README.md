# people: the options of the names question (CPU, no model)

Per paper, the distinct name spellings the candidates in the options of a lists run wrote (every member of an
option, not only the one it shows). **A spelling is one option of the names question, and nothing is merged** (the
user, 2026-12-09): the model is shown every name the candidates wrote, on one
line separated by "; ", and writes the names it is sure of (the choose step). The lists step gives the question whose
option is a whole author list; this step gives the question whose option is one name, from the same lists run. It
reads no true author, scores nothing and chooses nothing.

Why nothing is merged. The step before (2026-12-08) showed one option a person, the people told apart by the core's
rule (`shared_core.authorship.people.assign_people`: the prior work's matcher, so the same surname and first initial
are one person) and shown by the first spelling. That merges different people: on the lists run
lists/2026-12-01_qwen3-32b_starts-all-v3, "Karen L. Schmitz" and "Kathryn H. Schmitz" were one option, as were "Tetsuo
Imai" and "Toshio Imai", and only the first spelling was shown. What showing every spelling gives up: one person
written two ways ("Ann Lee", "A. Lee") is two options, and the line is longer: a median of 26 spellings a paper over
the first 8 starts and 93 over all 32 (at most 117 and 326; Qwen3-32B's lists runs), 104 over all 32 for Qwen2.5-72B
(at most 362; counted 2026-12-09). The step keeps its name: it still records each spelling's person, for later counts.

Worked example (the tests' made-up paper p1). Its options in the lists run:

| Option of the lists run | Names | Written by the candidates |
|---|---|---|
| 1 | Ann Lee, Bo Park | 0, 1 |
| 2 | Quin Wrong | 2 |
| 3 | A. Lee | 3 |

Its spellings, in the order first written:

| Spelling | Name | Person (recorded) | Candidates | Lists | Rank |
|---|---|---|---|---|---|
| 0 | Ann Lee | 0 | 2 (0, 1) | 1 | 1 |
| 1 | Bo Park | 1 | 2 (0, 1) | 1 | 2 |
| 2 | Quin Wrong | 2 | 1 | 2 | 3 |
| 3 | A. Lee | 0 (the matcher's Ann Lee) | 1 | 3 | 4 |

With `show: all` the options are 1 "Ann Lee", 2 "Bo Park", 3 "Quin Wrong", 4 "A. Lee": "A. Lee" is shown although the
matcher takes it for Ann Lee. With `show: 2` and `rank_by: candidates` they are 1 "Ann Lee", 2 "Bo Park"; the other
two stay in `spellings.jsonl.gz` with no option.

Why every member and not the option's names (fixed 2026-12-09, after an independent check of the people runs). A
lists option groups the candidates whose lists hold the same people under the matcher (surname + first initial) and
shows the names of one of them (`shown`); the step before read the options' names only, so the other members'
spellings never reached the menu: 711, 1,511 and 3,309 spellings of Qwen3-32B's first-8, first-16 and all-32 lists
runs (0.26-0.35% of them). Worked example, the real case (lists/2026-12-01_qwen3-32b_starts-all-v3, paper
fb36e824e30ba656d693498dcaf11347ee879980; the tests' Kato paper):

| Candidate | In option | Wrote |
|---|---|---|
| 1 (shown) | 2 "Takashi Kato, Shigeo Asano" | Takashi Kato; Shigeo Asano |
| 18 | 2 | Teruhiko Kato; Shigeo Asano |
| 22 | 2 | Tsuneo Kato; Shigeo Asano |
| 28 | 2 | Takeo Kato; Shigeo Asano |

The spellings of option 2, in order: Takashi Kato (1 candidate), Shigeo Asano (4), Teruhiko Kato (1), Tsuneo Kato
(1), Takeo Kato (1). Before the fix only Takashi Kato and Shigeo Asano were options, and Takashi Kato was counted for
all 4 candidates. The four Katos share one recorded person (the matcher's), and all four are shown.

| File | What |
|---|---|
| `pipeline.py` | `run_people`: the experiment file, the lists run it reads, the check that the lists run fits, the run record |
| `options.py` | one paper's options and candidates of the lists run turned into its spellings and the options of the names question; the check that the lists run's candidates and options agree; the checks before anything is written |
| `results.py` | the files, every column, the separator of the question's line (`NAME_SEPARATOR`), the loader, the run's README |

Reads: the one complete lists run tagged `lists_tag` (`lists.results.run_of_tag`; its options with `load_options`
and its candidates with `load_candidates`: `candidates.jsonl.gz` must be there, fetched if need be) and the ids of the
input papers. Writes: `data/runs/people/<date>_<model>_<tag>/` (`options.jsonl.gz`, `spellings.jsonl.gz`, `run.json`,
`README.md`).

    python starts_choice/scripts/people/run.py --exp people_starts_all_v3.yaml

Experiment files: `people_starts_first8_v3.yaml`, `people_starts_first16_v3.yaml`, `people_starts_all_v3.yaml`
(Qwen3-32B) and the same three with `_72b` (Qwen2.5-72B); each reads the lists run of its group (the first 8, the first
16 or all 32 candidates of each paper's pool: the lists step's `first_candidates`), and every spelling is shown.

## The rules

- The spellings: the distinct names written by the candidates in an option of the lists run: the `names` of every
  row of its `candidates.jsonl.gz` whose `option` is not null (the splitter's names of `used_text`, the cut rule
  applied, repeats included), each put on one line as the lists step puts an option's names
  (`shared_core.authorship.questions.numbered.one_line`). Candidates in a flagged list or in no option stay out. A
  non-shown member's spelling that carries a format flag the lists run excluded (its `settings.exclude_flags`, recorded
  in this run's settings) stays out too: the lists step flags a list by its shown names only, so without this a
  member's "Takashi Kato, Jr" or "Takashi Kato¹" would reach the question (code review, 2026-12-09). Each spelling is
  flagged alone with the lists step's own rule (`common/name_flags.flags_of`); the flag invisible_removed is not
  judged per spelling (it needs the raw answer text, which the lists run does not keep; 3 of the 286,844 lists (280,964 options and 5,880 flagged lists) of
  lists/2026-12-01_qwen3-32b_starts-all-v3 carried it). The shown member's names are the option's and are never
  filtered here. A name is the same spelling when it is the same text.
- The order "first written": the options by number; within an option first the shown candidate's names in the order
  written (they are the option's names, so the order of the rule before is a prefix and nothing shown before moves),
  then the other members by candidate number, each member's names in the order written. A spelling's number counts
  from 0 within the paper, in that order.
- The name shown: the spelling itself, as the candidate wrote it, on one line (single spaces, no final full stop).
- The person (recorded only): the core's rule over the paper's spellings (`assign_people`, rule A). It never decides
  what is shown or how many options there are. `run.json` counts the people (`written.people`, `people_per_paper`) and
  the papers where they differ in number from the lists run's own people (`written.papers_where_people_differ_from_lists`,
  `lists_run_people`; the lists run numbered its people over every spelling of every kept candidate, flagged lists
  included). Information, not a refusal.
- `candidates`: how many candidates in an option of the lists run wrote that exact spelling themselves, each counted
  once (in the example above Takashi Kato 1, Shigeo Asano 4). `lists`: the numbers of the options whose members wrote
  it.
- `rank`: 1 for the spelling written by the most candidates; a tie goes to the spelling written first.
- Which spellings are shown (`show` and `rank_by` in the experiment file, both required, no default in code):

  | `show` | `rank_by` | Shown | Order of the options |
  |---|---|---|---|
  | `all` | `null` | every spelling (the user, 2026-12-09) | the order first written |
  | a whole number k, at least 1 | `candidates` | the k spellings of the ranks 1..k; a paper with fewer shows them all | the order of the ranks |

  Any other pair is refused. To show only a part of the spellings later, only these two keys change.
- The option's number: from 1 within the paper, in the order shown. A question shows the options in an order of its
  own; this number is the option's identity.
- A paper without an option in the lists run has no spelling: no row in either file, counted in `run.json`
  (`written.papers_without_spellings`, `options_per_paper.papers_by_number["0"]`).
- An option row has `text` and `names` as a lists run's option has (`names` is a list of one name), so the choose
  step reads list options and name options alike.

## The checks

Refused before anything is written, as a lists run that does not fit (`options.members_problem`): the options'
`members` and the candidates' `option` numbers disagree (a member whose candidate row names another option or none, or
a candidate with an option number that is no member of it; a candidate listed as a member of two options is refused
only when its row names the first of them: the lists step cannot write that case), or an option's `names` are not its shown candidate's
names put on one line, each once (none of the 4 lists runs of Qwen3-32B and Qwen2.5-72B read on 2026-12-09 disagrees).

Refused before anything is written (`options.check_rows`; the run stops, it is a bug and not data): options not
numbered 1, 2, ...; a shown name that is empty, not on one line with single spaces and without a final full stop
(`shared_core.authorship.questions.numbered.one_line`), or holding ";" (the separator of the question's line,
`results.NAME_SEPARATOR`; none of the 3 lists runs of 2026-12-01 and 2026-12-09 holds one); a `names` that is not the
one shown name; two options of a paper showing the same text; two rows of one spelling; ranks that are not 1, 2, ...;
a spelling whose option number is not the one `options.jsonl` gives.

## Metrics

Nothing is measured against the true authors here. What `run.json` counts: the papers, the spellings, the people
(recorded), the options, the papers with an option and without a spelling, the options, spellings and people a paper
(min, max, mean; the options also by number), the people the lists run told apart in the same options
(`lists_run_people`) and the papers where the recorded persons differ in number (`written.papers_where_people_differ_from_lists`).

`options.jsonl.gz`, one row per paper and shown spelling:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `option` | the option's number within its paper, from 1, in the order the spellings are shown (show all: the order first written; show k: the order of their ranks) |
| `text` | the option as a question shows it: the spelling, on one line with single spaces, without a final full stop and without ";", as a candidate in an option of the lists run wrote it |
| `names` | [text], a list of one name: the column a lists run's option has, so later code reads list options and name options alike |
| `spelling` | the spelling's number within the paper, from 0, in the order first written (spellings.jsonl) |
| `person` | the spelling's person within the paper, from 0, in the order first written (shared_core.authorship.people, rule A, over the paper's spellings): recorded for later counts, never used for what is shown; two spellings with one person are two options |
| `candidates` | how many candidates in an option of the lists run wrote that exact spelling, each counted once |
| `lists` | the numbers of the options of the lists run (its options.jsonl) whose members wrote the spelling, ascending |

`spellings.jsonl.gz`, one row per paper and spelling, shown or not, in the order first written:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `spelling` | the spelling's number within the paper, from 0, in the order first written |
| `name` | the spelling as a candidate in an option of the lists run wrote it, on one line |
| `person` | as in options.jsonl |
| `candidates` | as in options.jsonl |
| `lists` | as in options.jsonl |
| `rank` | the spelling's rank within the paper, from 1: the most candidates first, a tie in the order first written |
| `option` | the spelling's number in options.jsonl; null when it is not shown |

## Refusals

An experiment file with a key missing or unknown or a value out of range; a `show` and `rank_by` that do not fit; no
complete lists run of the tag, or two; a lists run of other input files (sha256) or of other papers than the ones
read here (`common.upstream.check_options_run`); a lists run without `candidates.jsonl.gz` or whose candidates are not
what its `run.json` recorded (`lists.results.load_candidates`), or whose candidates and options disagree
(`options.members_problem`); a paper whose rows fail the checks; a run folder holding other
settings.

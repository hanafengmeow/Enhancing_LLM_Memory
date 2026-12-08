# people: the options of the names question (CPU, no model)

Per paper, the people named in the options of a lists run. **A person is one option of the names question**: the
model is shown the candidates' names, one person an option, and picks every name it takes for an author (the user,
2026-12-08). The lists step gives the question whose option is a whole author list; this step gives the question
whose option is one name, from the same lists run. It reads no true author, scores nothing and chooses nothing.

Worked example (the tests' made-up paper p1). Its options in the lists run:

| Option of the lists run | Names | Written by the candidates |
|---|---|---|
| 1 | Ann Lee, Bo Park | 0, 1 |
| 2 | Quin Wrong | 2 |
| 3 | Ann Lee | 3 |

Its people, in the order first written:

| Person | Candidates | Lists | Rank |
|---|---|---|---|
| Ann Lee | 3 (the candidates 0, 1, 3) | 1, 3 | 1 |
| Bo Park | 2 | 1 | 2 |
| Quin Wrong | 1 | 2 | 3 |

With `show: all` the options are 1 "Ann Lee", 2 "Bo Park", 3 "Quin Wrong". With `show: 2` and `rank_by: candidates`
they are 1 "Ann Lee", 2 "Bo Park"; Quin Wrong stays in `people.jsonl.gz` with no option.

| File | What |
|---|---|
| `pipeline.py` | `run_people`: the experiment file, the lists run it reads, the check that the lists run fits, the run record |
| `options.py` | one paper's options of the lists run turned into its people and the options of the names question; the checks before anything is written |
| `results.py` | the files, every column, the loader, the run's README |

Reads: the one complete lists run tagged `lists_tag` (`lists.results.run_of_tag`, `load_options`) and the ids of the
input papers. Writes: `data/runs/people/<date>_<model>_<tag>/` (`options.jsonl.gz`, `people.jsonl.gz`, `run.json`,
`README.md`).

    python starts_choice/scripts/people/run.py --exp people_starts_all_v3.yaml

## The rules

- The spellings: the distinct names of the paper's options of the lists run, in the order first written (the options
  in the order of their numbers, each option's names in the order written). A name is the same spelling when it is
  the same text.
- The people: this step numbers the people itself, by the core's rule over those spellings
  (`shared_core.authorship.people.assign_people`, rule A, the prior work's matcher, the one the scores use): a
  spelling joins the first person whose first spelling the matcher takes for the same person, else it starts a new
  person. A person's number counts from 0 within the paper, in the order first written.
- The name shown: the person's first spelling. "Ann Lee" in option 1 and "A. Lee" in option 2 are one person, shown
  as "Ann Lee" and named by the candidates of both options. The other spellings are not shown and not stored here
  (they are in the lists run). What it gives up: a fuller spelling written later, or the spelling written most
  often, is not the one shown; and two people the matcher takes for one (the same surname and first initial: "J. H.
  Kim", "J. S. Kim") are one option, shown as the first written.
- Why the lists run's own person numbers are not used: an option's `people` there is the list's person numbers
  sorted, one per name but not in the names' order, so it does not say which name is which person. Example (a real
  paper of the lists run starts-first8-v3): option 1 "J. Jung, H. Koenig, M. Edlinger, M. Scherg, T. Dierks" has the
  people [0, 1, 2, 3, 4]; option 2 "R. Grebe, H. Witte, M. Scherg, T. Waberski, G. Klösgen" has [3, 5, 6, 7, 8]: M.
  Scherg is person 3, the third name. Read name by name, one name gets two person numbers in 7,348 of that run's
  9,107 papers with options, and in 9,057 of the 9,108 of the lists run starts-all-v3 (counted on the two runs,
  2026-12-08).
- What numbering the people again gives up: rule A depends on the spellings it is given and on their order. The lists
  run numbered its people over every spelling of every kept candidate (the spellings as read, the candidates of
  flagged lists included); this step numbers them over the shown names of the options. So in a few papers this step
  tells another number of people apart than the lists run did. `run.json` records how many papers
  (`written.papers_where_people_differ_from_lists`) and the lists run's number of people (`lists_run_people`). It is
  information, not a refusal: the lists run's numbers are read for this count only.
- `candidates`: how many candidates of the paper's pool named the person: the members of every option that shows a
  name of the person, each candidate counted once. `lists`: the numbers of those options. An option that shows two
  names of one person is one list of that person.
- `rank`: 1 for the person named by the most candidates; a tie goes to the person written first. Every person has a
  rank, shown or not.
- Which people are shown (`show` and `rank_by` in the experiment file, both required, no default in code):

  | `show` | `rank_by` | Shown | Order of the options |
  |---|---|---|---|
  | `all` | `null` | every person (the user, 2026-12-08: "给所有的名字") | the order first written |
  | a whole number k, at least 1 | `candidates` | the k people of the ranks 1..k; a paper with fewer people shows them all | the order of the ranks |

  Any other pair is refused. To show only a part of the people later, only these two keys change.
- The option's number: from 1 within the paper, in the order shown. A question numbers the options again in the order
  it shows them; this number is the option's identity.
- A paper without an option in the lists run has no person: no row in either file, counted in `run.json`
  (`written.papers_without_people`, `options_per_paper.papers_by_number["0"]`).
- An option row has `text` and `names` as a lists run's option has (`names` is a list of one name), so the choose
  step reads list options and name options alike.

## The checks

Refused before anything is written (`options.check_rows`; the run stops, it is a bug and not data): options not
numbered 1, 2, ...; a shown name that is empty, or not on one line with single spaces and without a final full stop
(`shared_core.authorship.questions.numbered.one_line`); a `names` that is not the one shown name; two options of a
paper showing the same text; two rows of one person; ranks that are not 1, 2, ...; a person whose option number is
not the one `options.jsonl` gives.

## Metrics

Nothing is measured against the true authors here. What `run.json` counts: the papers, the people, the options, the
papers with an option and without a person, the options a paper (min, max, mean, the papers by number), the people
a paper (min, max, mean), the people the lists run told apart in the same options (`lists_run_people`) and the papers
where this step tells another number apart (`written.papers_where_people_differ_from_lists`).

`options.jsonl.gz`, one row per paper and shown person:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `option` | the option's number within its paper, from 1, in the order the people are shown (show all: the order the people are first written; show k: the order of their ranks) |
| `text` | the option as a question shows it: the person's name (the first spelling written), on one line with single spaces and without a final full stop, as the lists run wrote it |
| `names` | [text], a list of one name: the column a lists run's option has, so later code reads list options and name options alike |
| `person` | the person's number within the paper, from 0, in the order first written; this step's own (shared_core.authorship.people, rule A, over the options' shown names), not the lists run's number |
| `candidates` | how many candidates of the paper's pool named the person |
| `lists` | the numbers of the options of the lists run (its options.jsonl) that show a name of the person, ascending |

`people.jsonl.gz`, one row per paper and person, shown or not, in the order first written:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `person` | the person's number within the paper, from 0, in the order first written; this step's own (shared_core.authorship.people, rule A, over the options' shown names), not the lists run's number |
| `name` | the person's name: the first spelling written |
| `candidates` | how many candidates of the paper's pool named the person |
| `lists` | the numbers of the options of the lists run (its options.jsonl) that show a name of the person, ascending |
| `rank` | the person's rank within the paper, from 1: the most candidates first, a tie in the order first written |
| `option` | the person's number in options.jsonl; null when the person is not shown |

## Refusals

An experiment file with a key missing or unknown or a value out of range; a `show` and `rank_by` that do not fit; no
complete lists run of the tag, or two; a lists run of other input files (sha256) or of other papers than the ones
read here (`common.upstream.check_options_run`); a paper whose rows fail the checks; a run folder holding other
settings.

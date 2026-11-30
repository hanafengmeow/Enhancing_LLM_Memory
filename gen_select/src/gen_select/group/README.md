# group (Step 2): each paper's answers grouped into people and distinct lists, ranked by each rule (CPU)

## What it does

For every paper of a complete sample run (Step 1), its first `k` answers (sample indices 0..k-1) are grouped
(`grouping.py`, which calls the core's list rule, `shared_core.authorship.lists.group_answers`), the distinct lists are
ranked by every rule the experiment file names (`rankings/`, one file per rule plus one line in
`rankings/__init__.py`), and the people by every people's rule it names (`people_rankings/`, the same layout; user,
2026-11-11). Step 3 takes the top 2, 4 or 8 lists of one rule as the options of its multiple-choice question.
Changing `k` or a rule needs only this step again, no GPU.

- Names: as the scores split them (`shared_core...panel.answer_names`); an answer with no name gives no list.
- People (the core's `shared_core/authorship/people.py`): spellings the prior matcher matches at level 1-4, its rescues
  included ("Teplov A" = "Alexander Teplov"), either way round; rule A: each spelling, in the order written, joins the
  first person whose first spelling it matches. Two names of one person in one answer stay two names of the list.
- Lists (the core's `shared_core/authorship/lists.py`, since 2026-11-30): the same people (a multiset), name order
  ignored; shown as its answer that stopped by itself written most often (tie: earliest); when all were cut at the token
  limit, the earliest answer's names joined by "; ".
- Every line written and every sample row read is checked against its fields (`results.FIELDS`, `LIST_FIELDS`,
  `PERSON_FIELDS`; `sample.results.SAMPLE_COLUMNS`; `shared_core.common.answer_runs.rows`).

| Rule (`rankings`) | File | Order (ties: the earliest list) | Source |
|---|---|---|---|
| `count_then_names` (A, the main rule) | `rankings/count_then_names.py` | more answers first; equal: higher name frequency | the user, 2026-10-28 |
| `name_frequency` (B) | `rankings/name_frequency.py` | higher name frequency first | minimum Bayes risk (Bertsch et al. 2023; Jain et al. 2024) |
| `probability` | `rankings/probability.py` | higher mean log p per token first (from Step 1's token_logp) | Soft Self-Consistency (Wang et al., ACL 2024) |
| `total_probability` | `rankings/total_probability.py` | higher `total_logp` first: the log of the summed probability of the list's distinct answers, each the SUM of its tokens' log p, end token included | the user, 2026-11-11 |

| People's rule (`people_rankings`) | File | Order (ties: the person written first) | Source |
|---|---|---|---|
| `answer_count` (A) | `people_rankings/answer_count.py` | more of the k answers name the person first (`n_answers`; twice in one answer counts once) | the user, 2026-11-11 |
| `total_probability` (C) | `people_rankings/total_probability.py` | higher `total_logp` first: the log of the summed probability of the distinct answers that name the person | the user, 2026-11-11 |

Distinct answers: the same tokens (and both stopped or both cut) are one answer, counted once, the earlier one's log
p standing for both; so the total probability does not grow with how often an answer was sampled (that is the count
rules' measure). Example: answers of total log p -12 and -15 give log(e^-12 + e^-15) = -11.95.

Name frequency of a list: the mean, over its people, of the share of the k answers that name that person.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/group_<what>.yaml`) | every key required: `description`, `step` (group), `model`, `tag`, `sample_run` (`sample/<run id>`), `k`, `rankings` (rules of `rankings/`, each once, at least one), `people_rankings` (rules of `people_rankings/`, each once; may be empty) |
| the sample run | `sample.results.iter_samples`; checked: complete, the same model, at least `k` answers per paper, each row's fields, log p present when a rule that reads it is named (`probability`, `total_probability`, the people's `total_probability`) |

## Writes

`gen_select/data/runs/group/<date>_<model>_<tag>/`: `groups.jsonl.gz` (one line per paper, compressed once the run
is complete, as Step 1's answers; fields in `results.py`),
`run.json`, `README.md`.

## Columns

`groups.jsonl`, one line per paper: the fields and their meanings are defined once, in `results.py` (`FIELDS`, and
`LIST_FIELDS` / `PERSON_FIELDS` for the items of `lists` / `people`); every run's README prints them.

`run.json` also records the rules (`people_rule`, `list_rule`, `tie_rule`) and the sha256 of the sample run's file read.

Fields added on 2026-11-11 (`results.ADDED`: a line's `people_ranks`, a list's `total_logp`, a person's `n_answers`
and `total_logp`): every line written has them; the 7 runs made before do not, and `iter_groups` reads those without
them. A step that takes the top of a rule names it, and `common/group_run.py` refuses a run that did not rank by it.

## How to run

    python gen_select/scripts/group/run.py --exp group_<what>.yaml

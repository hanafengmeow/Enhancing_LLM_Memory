# group (Step 2): each paper's answers grouped into people and distinct lists, ranked by each rule (CPU)

## What it does

For every paper of a complete sample run (Step 1), its first `k` answers (sample indices 0..k-1) are grouped
(`grouping.py`), and the distinct lists are ranked by every rule the experiment file names (`rankings/`, one file per
rule plus one line in `rankings/__init__.py`). Step 3 takes the top 2, 4 or 8 lists of one rule as the options of its
multiple-choice question. Changing `k` or a rule needs only this step again, no GPU.

- Names: as the scores split them (`shared_core...panel.answer_names`); an answer with no name gives no list.
- People (`people.py`): spellings the prior matcher matches at level 1-4, its rescues included ("Teplov A" = "Alexander
  Teplov"), either way round; rule A: each spelling, in the order written, joins the first person whose first spelling
  it matches. Two names of one person in one answer stay two names of the list.
- Lists: the same people (a multiset), name order ignored; shown as its answer that stopped by itself written most
  often (tie: earliest); when all were cut at the token limit, the earliest answer's names joined by "; ".
- Every line written and every sample row read is checked against its fields (`results.FIELDS`, `LIST_FIELDS`,
  `PERSON_FIELDS`; `sample.results.SAMPLE_COLUMNS`; `common/rows.py`).

| Rule (`rankings`) | File | Order (ties: the earliest list) | Source |
|---|---|---|---|
| `count_then_names` (A, the main rule) | `rankings/count_then_names.py` | more answers first; equal: higher name frequency | the user, 2026-10-28 |
| `name_frequency` (B) | `rankings/name_frequency.py` | higher name frequency first | minimum Bayes risk (Bertsch et al. 2023; Jain et al. 2024) |
| `probability` | `rankings/probability.py` | higher mean log p per token first (from Step 1's token_logp) | Soft Self-Consistency (Wang et al., ACL 2024) |

Name frequency of a list: the mean, over its people, of the share of the k answers that name that person.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/group_<what>.yaml`) | every key required: `description`, `step` (group), `model`, `tag`, `sample_run` (`sample/<run id>`), `k`, `rankings` (rules of `rankings/`, each once) |
| the sample run | `sample.results.iter_samples`; checked: complete, the same model, at least `k` answers per paper, each row's fields, log p present when `probability` is named |

## Writes

`gen_select/data/runs/group/<date>_<model>_<tag>/`: `groups.jsonl` (one line per paper; fields in `results.FIELDS`:
`paper_id`, `k`, `no_name_samples`, `lists`, `people`, `ranks`), `run.json`, `README.md`.

## Columns

`groups.jsonl`, one line per paper; the fields and their meanings are defined once, in `results.py` (`FIELDS`, and
`LIST_FIELDS` / `PERSON_FIELDS` for the items of `lists` / `people`), and every run's README prints them. In short:
`paper_id`, `k`, `no_name_samples`, `lists` (each: `list_id`, `people` as person numbers, `samples`, `n_answers`,
`first_sample`, `shown_text`, `name_frequency`, `mean_logp`), `people` (each: `person`, `name` = its first spelling,
`spellings`), `ranks` (`{rule: [list_id, ...]}`).

`run.json` also records the rules (`people_rule`, `list_rule`, `tie_rule`) and the sha256 of the sample run's file read.

## How to run

    python gen_select/scripts/group/run.py --exp group_<what>.yaml

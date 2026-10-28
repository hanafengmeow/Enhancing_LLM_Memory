# group (Step 2): each paper's answers grouped into people and distinct lists, ranked by each rule (CPU)

## What it does

For every paper of a complete sample run (Step 1), its first `k` answers (sample indices 0..k-1) are grouped
(`grouping.py`), and the distinct lists are ranked by every rule the experiment file names (`rankings/`, one file per
rule plus one line in `rankings/__init__.py`). Step 3 takes the top 2, 4 or 8 lists of one rule as the options of its
multiple-choice question. Changing `k` or a rule needs only this step again, no GPU.

- Names: as the scores split them (`shared_core...panel.answer_names`); an answer with no name gives no list.
- People, as in the prior work: the same surname + first initial (`shared_core.authorship.names.shown_key`, the
  matcher's level 4; middle names not compared) across answers; two names with one key in one answer stay two people.
- Lists: the same people (multiset of keys), name order ignored; shown as the model wrote it most often (tie: earliest).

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
| the sample run | `sample.results.iter_samples`; checked: complete, the same model, at least `k` answers per paper |

## Writes

`gen_select/data/runs/group/<date>_<model>_<tag>/`: `groups.jsonl` (one line per paper; fields in `results.FIELDS`:
`paper_id`, `k`, `no_name_samples`, `lists`, `people`, `ranks`), `run.json`, `README.md`.

## Columns

`groups.jsonl`, one line per paper (defined once in `results.FIELDS`):

| Field | Meaning |
|---|---|
| `paper_id` | the paper |
| `k` | how many of the paper's answers were grouped (sample indices 0..k-1) |
| `no_name_samples` | the sample indices of the answers that named nobody: no list |
| `lists[].list_id` | the list's number within the paper (0, 1, ... in the order first written) |
| `lists[].people` | its people, keys surname + first initial (a key twice = two people) |
| `lists[].samples` | the sample indices of the answers that wrote it |
| `lists[].n_answers` | how many answers wrote it |
| `lists[].first_sample` | the first of them (the tie rule) |
| `lists[].shown_text` | the list as the model wrote it most often (a tie: the earliest) |
| `lists[].name_frequency` | the mean, over its people, of the share of the k answers that name that person |
| `lists[].mean_logp` | the mean, over its answers, of their mean log p per token, end token included; null without log p |
| `people[].key`, `people[].spellings` | each person and its spellings as written, with the sample indices of each |
| `ranks` | `{rule: [list_id, ...]}`, the lists in each rule's order |

`run.json` also records the rules (`people_rule`, `list_rule`, `tie_rule`) and the sha256 of the sample run's file read.

## How to run

    python gen_select/scripts/group/run.py --exp group_<what>.yaml

# Shared metrics -- how an open answer is scored

Every stage that scores an open-question answer (filter, steer) uses `recall.py`. The rules are the
old team's, word for word (their scorer is vendored in `src/elm/vendor/`), so our numbers can be
compared with the "Dreaming Up Authors" paper.

## How an answer becomes M, H and U

1. The answer is cleaned (`clean_generated_text`): a `<think>...</think>` block is removed, a
   preamble like `Authors:` or `The authors of <paper>:` is removed, quotes and a leading `;` or
   `,` are stripped. Known limit, kept on purpose to match the old team: "The authors are: ..." is
   NOT cleaned (there is no rule for "are"), so that preamble sticks to the first name.
2. The answer is split into names on `;` first, then on commas (the old team's open-model splitter).
3. Every name is matched to a true author at a match level from L1 (exact) to L5 (last name only).
   A pair counts as matched only at levels 1-4 (`evaluation.match_level_threshold: 4`; level 4 =
   same last name + same first initial). A level-5 pair (last name only) costs twice: one H and one U.

## Metrics

| Metric | Meaning |
|---|---|
| `m` (M) | Matched: true authors the model named correctly. |
| `h` (H) | Hallucinated: names the model gave that are not true authors. |
| `u` (U) | Unretrieved: true authors the model did not give. |
| `hr1` | 1 - M / max(H + M, U + M): max-normalised error rate. Empty (NaN) if both are 0. |
| `hr2` | (H + U) / (M + H + U): 1 minus the Jaccard similarity. 0 = perfect, 1 = nothing right. **HR2 > 0.5 = "can't say"** (`evaluation.recall_failure_threshold`). |
| `hr3` | 2HU / ((H + M)U + (M + U)H): harmonic rate, highest when the model both invents and omits. 0 (not empty) when the denominator is 0. |
| `hr4` | H / (M + H): share of the model's names that are made up. Empty (null) if it gave no names. |
| `hr5` | U / (M + U): share of the true authors that were missed. |
| `perfect` | 1 if H = 0 and U = 0 (the full list, nothing extra), else 0. |
| `n_names` | Number of names in the answer. |
| `matched` | The true authors behind `m` (list). |
| `hallucinated` | The model's names behind `h` (list). |
| `unretrieved` | The true authors behind `u` (list). |

Worked example. True authors `Li Wei; Maria Costa; John Park`, answer `Li Wei; David Chen`:
M = 1 (Li Wei), H = 1 (David Chen), U = 2 (Maria Costa, John Park), so HR2 = 3/4 = 0.75 ("can't
say"), HR4 = 0.5, HR5 = 2/3, perfect = 0, n_names = 2.

## Our scorer reproduces the old team's scores

The old team's open-question results for Qwen3-32B and Mistral-Small-24B are in
`data/external/qwen3_32b_open_recall_scored.tsv.gz` and `mistral_small_24b_open_recall_scored.tsv.gz`
(their stage 1 + stage 2; one row per paper, 9,108 rows; read only). Columns: `paper_id`, `field`,
`citation_count`, `citation_bin`, `title`, `year` (empty for the 7 papers with newline titles),
`generated_text` (the raw answer), `predicted_authors` (the names found, joined with ", "), `hr2`,
`hr4`, `hr5` (an undefined rate is written `0.0` there; our files write null), `n_match` (M),
`n_hal` (H), `n_unretr` (U), `is_hallucinated` (1 if HR2 > 0.5), `n_gt_authors` (true authors as
the old pipeline counted them), `n_pred_authors` (names in the answer).

`tests/authorship/metrics/test_recall_matches_old_team.py` scores every `generated_text` again and
gets the same M, H, U and HR2 for 9,096 of 9,108 papers in both files. The other 12 are papers where
the old pipeline split the *true* author list wrongly (`n_gt_authors` differs from `n_authors`); we
use the JSON list from `eval_sample_9108.csv.gz`, so our numbers are the correct ones there.

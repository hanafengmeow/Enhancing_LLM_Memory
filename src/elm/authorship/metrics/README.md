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
| `hr2` | (H + U) / (M + H + U): 1 minus the Jaccard similarity. 0 = perfect, 1 = nothing right. **HR2 > 0.5 = "can't say"** (`label.recall_failure_threshold`). |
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

### The panel (`panel.py`; plan v3, section 1.2)

`panel(true_authors, text, finish_reason)` is what the filter and steer stages record for every open
answer. The answer is classed (`classify`) and the text around the name list is stripped
(`strip_preamble`), then the same `Scorer` counts M, H and U, so the model's format does not change
the counts; the raw text is scored the old way as well (`*_raw`). The six example answers of plan v3
section 1.2 are the test cases (`tests/authorship/metrics/test_panel.py`). `PANEL_METRICS` names the
measures a steering effect is read on (the steer summary's answers metrics, the evaluate stage's tests):
the numeric keys below except `first_author_full_name` and the `*_raw` copies, `info` first.

| Column | Meaning |
|---|---|
| `parse_class` | How the answer was read before matching (a `<think>` block is removed first and does not count): `clean_list` (only names separated by `;`); `preamble` (text around the list was stripped: a sentence such as "The authors are:" or "The authors of 'X: Y' are:", quotes, markdown, a note after a blank line, one name per line); `refusal` (no `;` list and a sentence about not knowing, e.g. "I cannot provide the authors...", "Unknown": counts 0 names); `empty` (no text); `cut_off` (`finish_reason` is `length`, the token limit was hit; the complete names are scored, the last one is not, see below). |
| `names` | The names found after the stripping, in the answer's order (the splitter of `recall.py`), without the entries that are not names (see "Cleaning rules" below: "et al.", and the last name of a cut-off answer). `n_names` is their number. `answer_names(text, finish_reason)` returns this list without the true authors. |
| `info` | Recall: M / (M + U), the share of the true authors that were named. |
| `truth` | Precision: M / (M + H), the share of the names given that are true authors; 1 when no name was given. |
| `truth_x_info` | `truth` x `info`, the summary ITI uses (Li et al. 2023). Adding wrong names lowers `truth` and so the product (and `f1`); a true author added raises them, even when a fabrication comes with it (plan v3 section 1.2). So the summaries do not keep H flat: H (`h`) and the number of names are guarded separately. |
| `f1` | 2M / (2M + H + U), the standard combination of precision and recall. |
| `fa1` | 1 if the first name in the answer matches the first true author (levels L1-L4), else 0. |
| `first_is_any_true` | 1 if the first name in the answer matches any true author. |
| `first_author_anywhere` | 1 if the first true author is matched anywhere in the answer. |
| `exact` | 1 if H = 0 and U = 0 (`perfect` under the panel's name). |
| `m_strict` | M with a stricter match: a pair counts only at levels L1-L3 (an L4 pair, surname + first initial, is demoted like an L5 one). "P. Shaver" no longer matches "Phillip Shaver". |
| `info_strict` | `m_strict` / (`m_strict` + the true authors not strictly matched): the strict Info. Read it on the papers whose `first_author_full_name` is 1; on a paper stored as initials every true name is an L4 match at best, so the strict Info is 0 by construction. |
| `first_author_full_name` | 1 if the true first author is stored with a full first name ("Shelley Wu", not "S. Wu"; `names.has_full_first_name`): the papers on which the strict match is meaningful. A property of the paper, the same for every answer. |
| `pairs`, `levels`, `hallucinated`, `unretrieved`, `weak` (`answer_matches`) | Not a column of the filter or steer files (they store the counts): `answer_matches(true_authors, text, finish_reason)` returns, for the answer cleaned as the panel cleans it, its `names`, the matched pairs behind `m` as `[model's name, true author]` (`Scorer.match_pairs`: the same level-1-4 pairs `score` counts), `levels`, the match level of each pair in the same order (`Scorer.match_levels`: 1 exact, 2 Unicode-folded, 3 also depunctuated, 3.5 the full given name with its components swapped, 4 surname + first initial; the evaluate stage's rescues.csv counts a rescued paper by its best level, 3.5 as L4 like the strict match), the made-up names behind `h`, the true authors behind `u`, and `weak`, the level-5 pairs (the last name only, `Scorer.weak_pairs`), which the panel demotes: their name is counted in `h` and their author in `u`. The analysis stage reads them for the made-up names, the near misses, the position of each match and the names behind a recall state (E6 leaves the weak names out of both kinds). Example: true `A. Smith; B. Jones`, answer `J. Smith; B. Jones`: pairs [(B. Jones, B. Jones)], levels [1.0], hallucinated [J. Smith], unretrieved [A. Smith], weak [] (the initial J. contradicts A.: no match at any level); true `Albert Smith`, answer `John Smith`: weak [(John Smith, Albert Smith)]. |
| `m_raw`, `h_raw`, `u_raw`, `hr2_raw` | M, H, U and HR2 of the answer scored the old way (`Scorer.score` on the text as generated, with only the old team's cleaning): the numbers comparable with the old team's. |

**Better direction** (`panel.better_sign(metric)`, `LOWER_IS_BETTER`, `NEUTRAL`): +1 when a larger value is better
(most metrics: `m`, `info`, `fa1`, the margins), -1 when a smaller one is (`h`, `u`, `hr2` and their `_raw` forms: a
push that lowers HR2 helps), 0 for `n_names` (a plain count of the names written, neither better nor worse: user,
2026-11-30). Every rank among controls, helped/hurt share and bar (steer `rank_in_cell`, `bar`, `above_bar`; evaluate
`rank`, `share_helped`, `share_hurt`; analysis E5 `rank_in_cell`, `rank_pooled`) reads it; with 0 they are empty, and
the keep rules accept only +1 metrics. Example: HR2 effects of a vector -0.0014 and of its controls -0.0010, +0.0005:
rank 0, it lowers HR2 most. Runs before 2026-11-30 read every metric as +1 (Gemini audit AC-1).

Worked example (true authors A, B, C). Answer `The authors are: X; A; Y; Z` is `preamble`; after the
stripping M = 1, H = 3, U = 2: `info` = 1/3, `truth` = 1/4, `truth_x_info` = 0.08, `f1` = 0.29, `hr2` =
0.83, `fa1` = 0 (the first name is X), `first_author_anywhere` = 1. Scored the old way, "The authors
are: X" stays glued to the first name, so `h_raw` counts it as a made-up name.

### Cleaning rules of the panel (fixed 2026-10-14 after an audit)

Three rules decide which text is scored as names. They change only the cleaned columns; the `*_raw`
columns and `recall.py` (the old team's scoring) are kept as they are. On the 27,324 real answers
(the old team's Qwen3-32B and Mistral-Small-24B files, our Qwen3-32B filter run) the three rules changed
9 answers, all through rule 2 ("et al."); every other answer gives the same names and counts as before.

1. **A colon inside an echoed title does not end the preamble.** The last `:` before the first `;` ends
   the preamble only if the sentence does not go on after it (a lower-case `are`, `is`, `were`, `was`,
   `include(s)`, `including` or `by` as a whole word before the first `;`). If it goes on, the
   sentence rule is tried on the text after the colon, then on the whole text; if neither applies, the
   colon cut stays. Example (true authors Shelley Wu; Jae Park; Kim Lee):
   `The paper 'Deep Learning: A Review' was written by Shelley Wu; Jae Park; Kim Lee`. Before, the cut
   was at "Learning:", the first name was "A Review' was written by Shelley Wu" and M = 2, H = 1, U = 1,
   FA@1 = 0 (the filter stage's `own_first_name`, read from `names[0]`, was that sentence). Now the
   names are Shelley Wu; Jae Park; Kim Lee: M = 3, H = 0, U = 0, FA@1 = 1, exact = 1. `Answer: The
   authors are A; B` is read as `A; B` the same way; `The authors of 'X: Y' are: A; B` still cuts at
   "are:". Known limit: the old team's cleaning (`clean_generated_text`, applied first and kept as it
   is) already cuts `The authors of "Stress: strains" are A; B` at the first colon, so the first name
   stays `strains" are A`; no real answer has this form.
2. **"et al." is not a name.** An entry `et al.` (`names.ET_AL`; any case, with or without dots:
   `et al`, `Et Al.`, `et. al.`) is dropped, and a trailing "et al." is cut from a name (`R. Pit et al.`
   -> `R. Pit`). "Mehmet Ali" is not touched (whole words only). Example: `Shelley Wu; Jae Park; Kim
   Lee; et al.` was M = 3, H = 1 (the made-up name "et al."), exact = 0; now M = 3, H = 0, exact = 1,
   n_names = 3. The raw columns still count it (`h_raw` = 1).
3. **A cut-off answer does not score its last name.** When `finish_reason` is `length` (parse class
   `cut_off`), the last name is dropped, since the token limit may have stopped it half-way, unless the
   text ends with a separator (`;` or `,`), where nothing is half-written. Example: `Shelley Wu; Jae
   Park; Kim Le` cut off was M = 2, H = 1 (Kim Le), U = 1; now the names are Shelley Wu; Jae Park, M =
   2, H = 0, U = 1, Truth = 1. A cut-off answer with one name scores 0 names. Without `finish_reason`
   (the default, None) or with `stop`, every name is scored as before. The panel has no column for the
   dropped name: `parse_class` = `cut_off` marks the answers concerned, and the dropped text is the end
   of `generated_text`.

When none of the rules applies, the stripped text is scored exactly as before (the regression test
`test_ordinary_answers_score_as_before`: `A. Adams; B. Brown`, `Authors: A. Adams; B. Brown`, ...).

## The fast-score margins (`margins.py`; plan v3, section 5)

Not a score of an answer: the log p of candidate lists written as the answer (teacher forcing), read per name
over the scored positions (at most 8 names, never "et al."). The label stage computes them unsteered from a gap
run, the steer stage under every setting; both read the lists by candidate index through `split_candidate_logps()`
(the true list, the false teams with a scored name in index order, the own first name) and call `margins()`.

| Metric | Meaning |
|---|---|
| `margin_pos1` | log p of the true first author minus the mean log p of the false teams' first authors. |
| `margin_all` | The same difference at every position of the true list where some false team has a name, averaged (the selector of the screens). |
| `margin_any_first` | The best true author written alone as the first name, minus the false mean at position 1. NaN without such candidates. |
| `own_margin` | log p of the true first author minus log p of the model's own first name. NaN without it. |

Every margin is NaN when the true list or the false teams are missing. Worked example (the module docstring):
true [-1, -2], false teams [-3, -4] and [-5], author alone -0.5, own name -2 give margin_pos1 = 3,
margin_all = 2.5, margin_any_first = 3.5, own_margin = 1.

## Shared statistics (`nonparametric.py`)

Not metrics of an answer: the rank and resampling statistics two stages use, written once. `average_ranks` gives
tied values their mean rank ([3, 1, 3, 2] -> [3.5, 1, 3.5, 2]); the evaluate stage's Spearman correlation and
analysis E6's AUC use it. `resamples` draws the bootstrap indexes from the caller's generator in chunks, and
`quantile_interval` takes the interval of the resampled statistics (`two_sided(level)` for the evaluate stage's
`ci_level`; analysis E4 keeps its 2.5% and 97.5% quantiles, so its finished run rebuilds the same).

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

# starts_choice: design (as decided and as built)

The current design only: what each step builds, from what, what it writes, who reads it, and what is fixed. Every
change adds one line to "Changes" at the end, in the same commit as the change. Numbers say which run they come from.

## What and why

The project's goal: a model holds long-tail facts it cannot recall. Stated for any fact (subject, relation, answer):
the model is asked the question, and its one greedy answer is wrong although the model would recognise the true
answer. The testbed is authorship: subject = a paper's title and year, relation = "written by", answer = the list of
authors.

The method needs no knowledge of the answer:

1. **Forced answer starts.** Read the model's probabilities for the first token of the answer. Take the k most likely
   tokens that differ as text. Force each one as the first token and let the model complete the answer greedily. This
   gives k candidate answers (the pool `starts`).
2. **The model's own choice.** Show the pool's distinct answers as options of one multiple-choice question and return
   the option the model gives the most probability.

Worked example (a tune question; observations/selection.md, the raw cases of routes-all-bins-known-tune): from the
pool of 8 forced starts the model's choice returned an answer that recovered "Francesco Haardt; Paolo Madau", true
authors the greedy answer had not named (matched by surname and first initial: the dataset stores their initials).

This experiment confirms, on held-out papers, the tune result of the exploratory study (observations/selection.md,
entry routes-all-bins-known-tune; run `experimental/data/runs/routes/2026-11-17_qwen3-32b_known-tune-all-bins-read`):

| On the 566 known tune questions of split v3 (Qwen3-32B) | True authors per question, returned answer minus greedy | True authors recovered / lost | Made-up names per question |
|---|---|---|---|
| starts, pool of 8, the model's choice | +0.118, 95% interval +0.079 to +0.162 | 81 / 14 | -0.01 (unchanged) |
| ordinary sampling (T = 0.7), pool of 8, the model's choice | +0.083, 95% interval +0.046 to +0.122 | 59 / 12 | +0.32 |

The greedy answers named 49 true authors over 43 of the 566 questions. Starts minus ordinary on the returned answer
(choice, pool of 8): +0.035, interval -0.007 to +0.080.

## Where it came from

The study `routes` of `experimental/` (code `experimental/src/experimental/routes/`, runs
`routes/2026-11-17_qwen3-32b_known-tune-all-bins` and `-read`). `experimental/` may never read test rows
(structure.md section 6), so the study graduates into this folder for the test (the user, 2026-11-25).

| | What | Why |
|---|---|---|
| Ported unchanged | the gold-free view of a paper; the forced starts and their greedy continuation; the ordinary pool from stored samples; the distinct answers of a pool; the forward scores; the choice question (prompt, seeded option orders, read-out, ties); the four selectors; the matching against the true authors (M, strict M, H, names); the tables' paired author-block intervals | the method and its reading are the tune run's |
| Left out | the `cues` arm; the gold-supplied choice diagnostic (`judge`); the novelty endpoint against 100 history samples | not part of the method under test (the test input also holds only the first 32 stored samples per paper) |
| Left out | taking pools from an earlier run (`--pools-from`); the construction endpoint; the displayed-option coverage; the donor null's sensitivity row; the value read; entity voting | readings of the study, not of the method under test |
| Added | every paper of a part with its group and part; shards; recall and jaccard; the group strata; `pools.csv`; the primary row in `run.json`; a README per run | the test covers all four groups in one pass and reports recall = M / (M + U) beside jaccard = M / (M + U + H) (docs/decisions.md, 2026-11-18) |
| Added refusals | a stored question that is not the open question the model is asked; a second run of test papers; `--limit` on the test part; an unknown citation bin (the study put it into the band >512); shard runs that do not fit | a rule a run could break is a refusal in code (code.md) |
| Changed | a pool is always named `<arm>@<k>` (the study dropped `@<k>` when it read one size only) | one name for a pool; the fixed setting reads three sizes, so its rows are the same |

### Copy check (2026-11-25, method-v4; done.md: a port changes no behaviour)

A one-off script outside the repository ran the study's pipeline (`experimental/scripts/routes/run.py`, `read.py`)
and this folder's two steps on the same papers and settings, and compared their outputs.

| | |
|---|---|
| Model | the tiny random Qwen3 model of the study's test (2 layers, seed 0) with the Qwen3-8B tokenizer; CPU |
| Papers | 41 known tune papers: every 14th row of `experimental/data/inputs/routes/papers_all_bins.jsonl`, all 13 citation bins |
| Settings | `experimental/config/routes_all_bins.yaml` made small: 8 starts, 8 ordinary samples, pools read at 4 and 8, the choice asked at 4, 12 tokens an answer; run twice, with batch size 8 and batch size 5 |
| Answer step | `candidates` (984 rows), `answers` (588 rows, the greedy rows among them), `choices` (42 rows): **identical** in values, row order and key order, in both runs |
| Evaluate step, per paper | `papers.csv`, 574 rows (paper x pool x selector): the reference's and the returned answer's M, strict M, H and names, their differences, the true authors recovered and lost: **identical**. Per pool: true authors named, covered, tokens, distinct answers: **identical** |
| Evaluate step, tables | the study's 56 summary rows (band x pool x selector) against this folder's rows of group all: papers, the differences of M, strict M, H and names with both interval ends, identities recovered and lost, papers rescued and lost: **identical**; the 28 rows of `direct.csv` (starts minus ordinary, with interval ends) and the covered share with its starts-minus-ordinary difference: **identical** |
| After the code review (P2-1, the same day) | the answer step also stores its raw measurements: `token_ids` (starts candidates), `token_logps` (answers), `order_probs` and `order_token_probs` (choices), each written after the tune run's keys. The check was run again, both batch sizes: with these keys removed, `candidates`, `answers` and `choices` are **identical** to the study's (values, row order, key order); the new keys come last in every row (492 of the 984 candidate rows, the starts ones, all 588 answer rows, all 42 choice rows); the evaluate step's comparisons above are **identical** as before |
| Not compared | recall and jaccard (new here: tested by hand-computed examples); the donor null (here the donors come from the input file itself, in the study from another file); the group strata (new here) |
| Not run | the real tune run evaluated again by this folder's evaluate step: its row files are in the Hugging Face backup only |

With the random model the forced starts name almost no true author, so the non-zero true-author counts in this check
come from the ordinary pool (the stored samples) and the greedy answers; H and names are non-zero for both pools.

## The fixed setting (from tune; no value is changed)

`config/experiments/answer_test_v3.yaml`, the values of `experimental/config/routes_all_bins.yaml`:

| Setting | Value |
|---|---|
| Model | qwen3-32b |
| Pool `starts` (the method) | the 32 most likely distinct first answer tokens, each forced and continued greedily (`n_starts: 32`) |
| Pool `ordinary` (the comparator) | the paper's first 32 stored samples at T = 0.7 from gen-select's sample run, reused as stored (`n_ordinary: 32`) |
| Answer length | 96 tokens (`max_new_tokens`), as Step 1 |
| Pool sizes read | the first 8, 16 and 32 candidates of each pool (`prefix_ks`) |
| Choice question | asked at pool size 8 only (`choice_ks`); the tune template; 2 option orders; at most 8 options |
| Selectors | count, forward_sum, forward_mean, choice |
| Batch size, seed | 32, 11 |

## Step answer (GPU; `src/starts_choice/answer/`)

| | |
|---|---|
| Builds | per paper the two pools, each cut to 8, 16 and 32 candidates; the distinct answers of every pool and of the stored greedy answer with their forward scores; one choice question per pool of 8 |
| From | `data/inputs/papers_test_v3.jsonl`, built once by `scripts/answer/build_inputs.py` from a copy of CAA-2's pairs run `caa2/data/runs/pairs/2026-11-16_qwen3-32b_test-v3c` (the question, the stored greedy answer, the true authors, group, part, author block, citation bin, field) and an extract of gen-select's sample run (the first 32 stored samples per paper). Every test paper of split v3 is kept: 3,829 (known 2,274, unknown 1,106, notsure 398, recalled 51) |
| Sees | the arms get a paper without its true authors (`cohort.method_view`); an arm given them refuses |
| Shards | `--shard i/4`: papers i, i+4, i+8, ... of the file, counted from 1 (about 958), into a run of its own, tag `test-v3-s<i>of4` |
| Writes | `data/runs/answer/<date>_qwen3-32b_test-v3-s<i>of4/`: `candidates`, `answers`, `choices` (`.jsonl.gz`), `run.json` (the shard, the part, the input's sha256), `README.md` |
| Raw measurements kept | the token ids of every forced start's answer, the log p of every scored token of every distinct answer, and each option order's read-out of every choice question (the letters' raw probabilities and the letter tokens' own), so another reading (one option order, a position bias, another forward score) needs no new GPU run (data.md) |
| Read by | the evaluate step, through `answer.results.load_shards` |

Nothing is scored against the true authors in this step.

## Step evaluate (CPU; `src/starts_choice/evaluate/`)

| | |
|---|---|
| Builds | per paper, pool (arm x size) and selector: the returned answer scored against the true authors, beside the reference |
| Reference | the stored greedy answer of the same paper (`greedy_text`, Step 1's), as on tune |
| From | exactly one complete answer run per shard (tags `test-v3-s1of4` .. `s4of4`), the same settings and input sha256, every paper of the input once; else refused. Their run ids are recorded as upstream runs |
| Metrics | M (true authors named), strict M (match levels L1-L3), H (made-up names), names written, recall = M / (M + U), jaccard = M / (M + U + H) |
| Strata | group (known, notsure, recalled, unknown, all) x citation band (all, <=32, 33-512, >512) |
| Intervals | every difference is paired over papers; 95% percentile bootstrap over author blocks (`shared_core.stats.paired.bootstrap_ci`, 2,000 resamples), as CAA's and BiPO's test statistics |
| Writes | `data/runs/evaluate/<date>_qwen3-32b_test-v3/`: `papers.csv`, `pools.csv`, `summary.csv`, `direct.csv` (starts minus ordinary), `coverage.csv`, `donor_null.csv`, `run.json` (the primary row with its numbers), `README.md` |
| Donor null | per paper up to 5 other papers of the input with the same field and citation bin and another author block (seeded); how many of their true authors the same pool names |

Every column: the "Metrics" table of each step's README.md.

## Fixed before the test (the user, 2026-11-25)

| | |
|---|---|
| Setting | the one above; no value is chosen or changed on test |
| Papers | every test paper of split v3 (3,829), in one pass, 4 shards |
| Runs | the test part is run once with this setting. In code: the answer step refuses `--limit` on the test part and refuses papers that a complete run of another name already answered |
| Primary row | pool `starts`, size 8, selector `choice`, minus the greedy answer; **true authors per question (M)**; group known (2,274 test papers); every citation band. `evaluate_test_v3.yaml` names it and `run.json` records it |
| Secondary rows | starts minus ordinary (`direct.csv`); H; strict M; recall; jaccard; every group, with the recalled group as the harm check; the three citation bands |

## Decision tree

| Outcome of the primary row | What it means | Next |
|---|---|---|
| the 95% interval lies above 0 | the method is confirmed on held-out papers | it is compared with BiPO's and CAA's test rows on the same test papers |
| the interval includes 0 | the tune gain did not replicate (as for the steering methods) | reported as such; the per-group and per-band rows are read to see where it went |
| the recalled papers lose true authors (their row of `summary.csv`) | harm on papers the model already answers | reported beside the gain, whatever the primary row says |

## Not measured here

- The choice question at pool sizes 16 and 32 (asked at 8 only, as on tune).
- Novelty against the 100 history samples (the input holds 32 samples per paper).
- The cues arm and the gold-supplied choice diagnostic.

## Open

- An answer run is not resumable (as the study's): a job that is cut starts its shard again.

## Runs

| Run | What |
|---|---|
| | |

## Changes

- 2026-11-30 (code review of d51ca30 and 7957af0, its four P3s; the user: "小问题都改"): the refusal the line below
  added to `matched` is removed with its test: it could not fire (the matcher puts every true author among the named
  or the left out, and `copies` keeps every match; the test had to feed an impossible match). The evaluate README said
  a pool names as many copies as its best answer; the code keeps, per duplicated name, the most copies of any answer
  (true "X; X; Y; Y", answers "X; X" and "Y; Y": 4; 9 test papers hold two different duplicated strings): the text
  now says so, with a test. No number changed, no run read again.
- 2026-11-30 (Gemini audit SC-1, docs/discussions/gemini/audit_and_findings_2026-11-30.md; the user: "可以，发给它们去改吧"):
  the evaluate step counts each copy of a duplicated true author as one true author (the panel's `copies`, in the core
  since the same fix went into `experimental/`: the user, "好，一起改了"), as the shared panel does; it kept the matched true authors as a set of strings, so an answer naming both copies got M 1 and M + U
  fell below the number of true authors. Checked: 40 of the 3,829 test papers and 8 of the 1,833 tune papers (3 known,
  5 unknown) hold a string twice; on Step 1's 9,108 greedy answers the old count lost no copy (no greedy answer names
  both), so the stored greedy reference is unchanged; a pool's answers were not rechecked (the tune run's row files are
  on Hugging Face), so the tune tables may differ in the 3 known tune papers. `matched` now refuses matches that do not
  add up to the true list. The study's code counts the same way since that day (experimental/README.md); its stored
  runs, this design's tune numbers among them, were made with the old count and were not read again (the user: "先不用
  重做任何统计类的 单纯把代码改了").
- 2026-11-25 (code review of a59e8e0, P2-1): the answer step stores every raw measurement it computes (data.md), as
  new keys after the tune run's: `token_ids` in the starts candidates, `token_logps` in the answers, `order_probs` and
  `order_token_probs` in the choices; no value of the method changed (copy check above, run again). Same review: tests
  of the start-selection rule on crafted logits and of a choice that is not the first option; `--n-ordinary` of
  `build_inputs.py` is required (no default in code; the committed input rebuilt to a temporary file is byte-identical);
  the answer jobs ask 3 hours (the tune run's from-scratch segment took 44 min for 566 papers, a shard about 75 min by
  estimate); the unreachable candidate-count check removed (`prefix_pools` is the one refusal).
- 2026-11-25: where the run data lives (the user, 2026-11-25: "你按你觉得正确的做"; `.gitignore`): the row files of the
  answer step (`candidates`, `answers`, `choices`) and the evaluate step's two per-paper tables (`papers.csv`,
  `pools.csv`) go to the Hugging Face backup only; git keeps each run's `run.json` and `README.md` and the small tables
  `summary.csv`, `direct.csv`, `coverage.csv`, `donor_null.csv`, so every reported number can be read in git.
- 2026-11-25: the folder created (the user, 2026-11-25: run the forced starts on the test set): the study
  `experimental/` routes graduated into `starts_choice/` with the steps answer and evaluate, to confirm the tune result on the test part of
  split v3; the two arms starts and ordinary ported unchanged (copy check above), the cues arm, the diagnostic and the
  novelty endpoint left out; recall, jaccard, the group strata, shards and the test part's refusals added.

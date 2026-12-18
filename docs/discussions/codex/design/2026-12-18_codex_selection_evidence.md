# How much of the gain comes from choosing fewer replacements?

Fact (Codex session 01a27bab-b929-7d12-b82e-f44e77df9e44, 2026-12-18 11:26 UTC).
Offline exploration on Qwen3-32B and all 9,108 papers. No fresh inference. We have seen these outcomes.
The analysis covers all four temperatures. The two higher-temperature group files were available in the
gen-select worktree. Their run cards matched the cards in method-v4.

## Main observation

With Forced Start, A adds 0.416 percentage points of project Recall to frequency replacement.
When frequency is allowed exactly as many changes **on each paper** as A accepts, the difference
shrinks to 0.051 points (paired 95% interval 0.013 to 0.088). A still chooses better names in this
comparison. The larger difference also rewards the number and placement of edits across papers.

| Source and decision | Correct | Wrong | Recovered | Lost | Coverage % | Recall % | Kept perfect / 128 | Perfect now |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 1191 | 40564 | 0 | 0 | 4.528 | 3.065 | 128 | 128 |
| Forced 32, frequency | 1482 | 40273 | 639 | 348 | 5.398 | 3.294 | 68 | 77 |
| Forced 32, frequency given A's change count | 1542 | 40213 | 497 | 146 | 5.832 | 3.658 | 103 | 109 |
| Forced 32, frequency plus A | 1581 | 40174 | 520 | 130 | 5.947 | 3.709 | 102 | 108 |
| Sampling 0.7, all 100, frequency | 1593 | 40162 | 561 | 159 | 5.878 | 3.754 | 122 | 130 |
| Sampling 1.0, all 100, frequency | 1565 | 40190 | 564 | 190 | 5.859 | 3.683 | 112 | 120 |
| Sampling 1.3, all 100, frequency | 1343 | 40412 | 337 | 185 | 5.162 | 3.239 | 97 | 101 |
| Sampling 1.6, all 100, frequency | 1166 | 40589 | 98 | 123 | 4.505 | 2.927 | 89 | 98 |

Both count-matched rows change 12,905 names on the same 6,657 papers. The control borrows the
number accepted by A, then takes that many leading pairs in frequency order. It isolates **which**
names A replaces conditional on its edit budget. It cannot run independently of A. Relative to that
control A recovers 23 more and loses 16 fewer, for 39 extra matches. Strict matches rise from 313 to
318. One fewer originally perfect paper survives. A spelling-sensitive effect remains possible.

The full 100 samples at 0.7 give a strong frequency control. Its Recall advantage over Forced 32 plus A
is 0.045 points (paired 95% interval -0.096 to +0.183). It wins on 342 papers and loses on 331.
The generation budgets differ. At 32 draws each, using frequency alone, sampling at 0.7 leads Forced
by 0.224 points (0.045 to 0.415) despite matching 22 fewer authors. The reported comparisons are
exploratory, with pointwise intervals across multiple temperatures and rules.

Worked example. On paper 95e90d8b, Greedy and the 100-draw frequency rule at 0.7 return three correct
names and no mistakes. Forced 32 plus A returns one correct name and two mistakes. Among the 128
Greedy-perfect papers the two rules keep 122 and 102 respectively. Count retained perfect papers
separately, since a new perfect paper can hide one that was damaged.

## What the comparison can support

- Among 4,795 papers with 0 to 64 citations, average Recall moves from 0.518% to 0.816% under
  sampling 0.7 with 100 draws and 0.781% under Forced 32 plus A. Among 122 papers with over
  4,096 citations, the respective values are 31.752%, 35.231%, and 31.850%. These are descriptive.
- A possible explanation for better preservation is fewer opportunities to intervene. Of 41,755
  Greedy spellings, 28,370 recur in the 100 samples at 0.7 and 34,221 recur in the 32 forced starts.
  Only recurring incumbents can be replaced here. At 1.6 only 3,973 recur in 100 samples.
- Sampling 0.7 with 100 draws proposes 16,882 pairs. Of these, 11,438 have both exact spellings
  scored in the Forced 32 pool. Restricting both selectors to these same pairs on all papers,
  A changes Recall by -0.011 points (-0.064 to +0.042). Missing scores affect 3,576 papers.
  This restricted result does not estimate the effect on the missing pairs.
- The historical Gen Select runs rank, truncate and ask multiple-choice questions. Here we read
  the original sampled groups before that truncation. No historical MC answer acts as an A score.

## Replay and table keys

Source checkout 1c7fa4b0, unchanged scoring inputs. Read all three papers_*_v3 files in
`starts_choice/data/inputs` by paper_id. Reuse the exact project reader on greedy_text and
greedy_finish. The paper ordering for resampling is build, test, tune. Source runs:

- `starts_choice/people/2026-12-09_qwen3-32b_starts-all-v3c`, options.jsonl.gz, field candidates.
- `starts_choice/recognize/2026-12-17_qwen3-32b_binary-k32-v1-s{1..18}of18`, binary.jsonl.gz.
  All 935,827 (paper_id, text) keys aligned uniquely and score equalled l_yes minus l_no within
  1e-8. This checks arithmetic and coverage, not a fresh model forward pass.
- `gen_select/group/2026-11-11_qwen3-32b_t{07,10,13,16}-nocut-n100-first100`, groups.jsonl.gz.
  Count distinct zero-based sample indices for each exact spelling, irrespective of its people group.
  Use indices 0 to 99 for the original budget and 0 to 31 for a generation-count control.
  Different prompting, cleaning and token costs remain possible sources of variation.

Pair the lowest-frequency present Greedy names with the highest-frequency non-Greedy names,
each used once. The source order is the options file order for Forced and increasing first sample
index for sampling, with serialized spelling order resolving equal first indices. Break frequency ties
later first on the incumbent side and earlier first on the challenger side. Require a strict count
increase. For A also require a strict increase in stored score. Do not repair or rematch rejected pairs.
Keep unpaired names. Preserve answer order and reparse through shared_core.authorship.metrics.answers
with finish reason stop. If the size changes, retain the original answer on that paper. This affected
35 papers for 100 samples at 0.7 and zero for Forced. No identity merging.

[Full counts](selection_full.csv) use source, number of generations and rule in condition.
t07 means sampling at 0.7. freq uses every eligible pair. both_scored_freq and both_scored_A
exclude pairs lacking either stored A score from both comparators, keeping the original name.
For Forced, every pair has both scores. match_32_count_matched is the within-paper diagnostic.
The final four fields describe availability before the guard and any restriction. A blank is inapplicable.

M and H count matched and unmatched output names. Match one-to-one at L1 through L4. strict_M uses
L1 through L3. Recovered and lost use the difference between matched reference index sets per paper.
Coverage averages M / gold count and Recall averages M / (gold count + H), in percent. Perfect
requires the entire correct set. kept_perfect counts papers perfect under both outputs. changed_papers
and swaps count implemented changes. recall_up and recall_down compare each paper with Greedy.

[Paired contrasts](selection_contrasts.csv) subtract right from left. M is per 100 papers, C and R
are Coverage and Recall in percentage points. Low and high are 2.5 and 97.5 percentiles of 2,000
paired resamples of the 7,222 sorted block_id values with replacement, NumPy default_rng seed 42,
reweighting by papers. Zero changes remain in the denominator.

## Proposed by Codex, pending implementation

Implement the frequency control and the conditional change-count diagnostic first. Compare the
same proposals with and without A. A useful method should improve on a standalone frequency policy
and preserve its advantage when change counts are controlled. If the count-matched difference vanishes,
investigate decision timing rather than claiming better identification of names. Keep a separate test
for true answers the strict frequency gate cannot propose.

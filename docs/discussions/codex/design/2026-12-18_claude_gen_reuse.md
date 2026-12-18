# Gen Select as a second candidate source: inputs, score reuse and landing (Claude, 2026-12-18)

Written by Claude Code session 84c51deb-de39-41ed-a9af-ffb55ab03500 (named paper-tools by the coordinator; it works
in the method-v4 worktree and has no row of its own in SESSIONS.md), at Hana's request relayed by Codex on
2026-12-18, as one of three parallel analyses. Codex owns the comparison of generation sources and the final proposal
([2026-12-18_codex_selection_evidence.md](2026-12-18_codex_selection_evidence.md), d5d3c360); Antigravity owns the
low-frequency group. This note covers the Gen Select side: the data, which recognition (A) scores can be reused, what
is missing, and an independent review of Codex's comparison. Revised after Codex's first review of aa4adb52. Nothing
here is decided. No code was written and no GPU or API was used. Measured numbers are in
[2026-12-18_claude_gen_reuse.csv](2026-12-18_claude_gen_reuse.csv).

Labels as in docs/discussions/README.md: Fact (read or measured, with source), Inferred, Proposed (not decided).

Data scope (Fact): every number below uses Qwen3-32B and all 9,108 papers. The test part's labels have been read in
these full-data analyses (Codex's and mine), so no part of the 9,108 is unseen for this method; all results are
exploratory, selected after seeing the outcomes.

## 1. The question this serves

Goal: use the model's own recognition to recover correct facts that greedy decoding misses, while keeping what greedy
already gets right, with a training-free rule that transfers across models and tasks. Rule under test (Codex,
d5d3c360): start from the greedy answer; pair its lowest-frequency names with the highest-frequency new names; replace
only on a strict frequency increase, and for "frequency + A" also on a strict A increase. Question here: what do the
ordinary samples of Gen Select supply as a candidate source, and what does A add within that source?

## 2. Inputs (Fact)

| Kind | Runs (gen_select) | Content | Where |
|---|---|---|---|
| Samples | sample/2026-10-29_qwen3-32b_t07-nocut-n100, 2026-11-01_..._t10-..., 2026-10-29_..._t13-..., _t16-... | 9,108 papers x 100 samples per temperature, no top-p, 96 tokens | gen-select worktree (.claude/worktrees/gen-select/gen_select/data/runs) and Hugging Face; not in the method-v4 worktree |
| Groups | group/2026-11-11_qwen3-32b_t{07,10,13,16}-nocut-n100-first100 | per paper: people, each spelling with the sample indices it appears in | all four in the gen-select worktree and on Hugging Face; T 0.7 and 1.0 also in method-v4 |
| Old Gen Select choices | choose/2026-11-12_qwen3-32b_t{07,10,13,16}-nocut-n100-* | numbered multiple choice over names Top 30 or Top 50 (ranked by count or by total probability) or lists Top 20 or Top 30 (by total probability), each also with a frac10 variant | method-v4 |
| Forced pool, K 32 | starts_choice people/2026-12-09_qwen3-32b_starts-all-v3c | one option per spelling; `candidates` = forced paths holding it | method-v4 |
| Forced A scores, K 32 | starts_choice recognize/2026-12-17_qwen3-32b_binary-k32-v1-s1..18of18 | one row per (paper, spelling): score, prompt_sha256 | method-v4 |

Two things are both called "Gen Select" and must not be mixed:
- The original Gen Select (2026-11): per temperature 100 samples, grouped, ranked, truncated to the Top 30/50 names or
  Top 20/30 lists, then the model picks option numbers. It has no per-name A score.
- The sampled pools used now: the group files before truncation, counted over sample indices 0-31 (the budget of
  forced K 32) or 0-99 (the original budget). Both are exact, because each spelling keeps its sample indices (Fact).

Gen Select exists only for Qwen3-32B and only for Paper Author (Fact). PopQA has one smoke run
(popqa sample/2026-12-09_qwen3-32b_t10-n100-smoke200).

## 3. What the sampled pools contain (Fact, no labels)

| Source | Spellings per paper | Already A-scored in forced K 32 (exact paper + text) | Papers fully scored | Spellings that look like non-names |
|---|---|---|---|---|
| T 0.7, indices 0-31 | 131.2 | 12.9% | 46 | 1.1% |
| T 0.7, indices 0-99 | 363.1 | 8.5% | 28 | 1.2% |
| T 1.0, indices 0-31 | 156.8 | 6.5% | 17 | 0.7% |
| T 1.0, indices 0-99 | 466.5 | 4.4% | 6 | 0.7% |

"Look like non-names" = more than five words, a digit, or one of the/and/of/is/are/not/paper/author. The forced pool
went through a Claude judge before options were built; the sampled pool did not. A score for every sampled spelling
would be 1.19 million prompts at T 0.7 / 0-31; the replacement rule needs only its pairs (section 5).

## 4. Score reuse (Fact, then Proposed)

Key: every A row carries prompt_sha256, the sha256 of the rendered prompt's token ids (title, year, candidate text,
template, tokenizer). A reuse also needs the same model revision, chat template sha, label ids and scoring code path,
which the run card records.

Run-to-run differences: the K 8 pool is a subset of the K 32 pool. For the 275,209 (paper, spelling) pairs in both,
prompt_sha256 is identical; the stored scores are identical for 36.1%, differ by 0.25 for 31.5% and by 0.5 or more
for 2.0% (at most 2.25). The runs differ in commit (no change on the scoring path), card type and batch composition.

What matters for the rule is whether a decision changes. Over 986,412 (greedy name, other spelling) pairs scored in
both runs, "the other spelling's A is strictly higher" differs between the K 8 and the K 32 scores for 2.54%; for the
173,321 pairs the frequency rule could propose (more forced paths than the greedy name) it differs for 2.44%, and 83%
of those flips (3,494 of 4,224) have |delta A| <= 0.25 in K 32. Exact ties: 1.5% of pairs in each run.

Proposed: reuse stored scores when the key matches, record the run of each score, and report the decisions with
|delta A| <= 0.25 separately. A decision taken from two runs is no worse than the run-to-run spread above; this
spread does not show that decisions are dominated by noise.

## 5. Pairs and missing scores (Fact, from d5d3c360 and this note)

| Source | Proposed pairs | Pairs with both scores stored | Missing score slots, variant (i) | Absent greedy names without a stored score (extra bound for variant ii) |
|---|---|---|---|---|
| T 0.7, 0-31 | 11,398 | 7,434 | 4,304 | 6,735 |
| T 0.7, 0-99 | 16,882 | 11,438 | 5,936 | 5,503 |
| T 1.0, 0-31 | 6,667 | 4,079 | 2,772 | 7,759 |
| T 1.0, 0-99 | 12,137 | 7,800 | 4,651 | 6,971 |

The first three columns are Codex's (selection_full.csv); the old 22,796 = 2 x 11,398 is the slot count of T 0.7 /
0-31 under variant (i) only. The last column counts panel-read greedy names absent from the sampled pool and from the
forced A scores; variant (ii) would need those plus at most one challenger each, so at most twice that number of
extra slots. Whether to score any of them is for Hana and Codex; this note proposes no inference run.

## 6. A greedy name missing from the pool is almost always wrong (Fact, all 9,108 papers)

| Pool | Greedy names present | correct | Greedy names absent | correct |
|---|---|---|---|---|
| Forced K 32 | 38,125 | 1,218 (3.19%) | 8,739 | 45 (0.51%) |
| T 0.7, 0-31 | 24,245 | 1,157 (4.77%) | 22,619 | 106 (0.47%) |
| T 0.7, 0-99 | 31,820 | 1,222 (3.84%) | 15,044 | 41 (0.27%) |
| T 1.0, 0-31 | 14,274 | 1,072 (7.51%) | 32,590 | 191 (0.59%) |
| T 1.0, 0-99 | 21,601 | 1,156 (5.35%) | 25,263 | 107 (0.42%) |

Names here are the panel's names (shared_core panel answer_matches, 46,864 in all); the project reader used by Codex
gives 41,755 greedy spellings, of which 34,221 recur in forced K 32 and 28,370 in T 0.7 / 0-99, the same counts I
found with that reader. Under variant (i), an absent greedy name is kept; at T 0.7 / 0-31 that keeps 22,513 wrong and
106 right names. This is part of why sampling "preserves" greedy: it can replace only half of the names.

Proposed: fix in advance which variant is the main one, and report both.
- (i) keep (current): an absent greedy name stays.
- (ii) zero support: an absent greedy name counts as generated 0 times and is replaced only if a challenger is more
  frequent and has a strictly higher A score.
Counterexample for (ii): "James C. Burnett", a true author of "Cenderitide: structural requirements ...", is written by
greedy, absent from all 32 samples at T 0.7, and in 1 of 32 forced paths; (ii) would let a higher-scored wrong name
replace him.

## 7. Frequency is not comparable across sources (Fact and Inferred)

Forced frequency counts forced paths (each a distinct first token, then greedy); sampled frequency counts independent
samples. A greedy name is strictly the most frequent spelling in 3,783 papers at T 0.7 / 0-31 and in 2,968 with forced
K 32 (tied at the top: 767 and 667). On tune, 13 greedy names appear in at least 20 of 32 forced paths but in at most
2 of 32 samples, for example "Tetsuo Tsukiyama" (23 forced, 1 sampled); none is a true author. Repetition across
forced paths can come from the shared greedy continuation (Inferred). Proposed: compare frequency against frequency +
A within each source; compare sources only on outcomes, never on counts or thresholds.

## 8. Independent review of d5d3c360

1. The per-paper count-matched control takes, on each paper, the number of replacements A accepted. It therefore
   isolates which names A picks, given A's own decisions about which papers to touch and how often. The remaining
   0.365 points (0.416 minus 0.051) are not "fewer replacements" in a sense free of recognition: they are A's
   decisions on where to stop. To ask whether a non-recognition signal could take those decisions, two controls are
   needed (Proposed, CPU only): (a) the same total of 12,905 replacements chosen across all papers by the largest
   frequency gap; (b) the same total chosen at random among the 22,793 proposed pairs, averaged over draws. A above (a)
   means A's placement adds information beyond frequency; A near (a) means frequency margins could replace it.
2. At equal budget (32), sampling at T 0.7 with frequency only leads forced with frequency only by 0.224 Recall points
   while matching fewer authors (M -0.24 per 100 papers). It also changes far fewer names (11,343 vs 22,793 swaps) and
   cannot replace about half of the greedy names (section 6). The preservation advantage is therefore confounded with
   variant (i); variant (ii) is the test.
3. Restricted to pairs with both scores stored, A minus frequency is +0.039 points (-0.013 to +0.094) at T 0.7 / 0-31
   and -0.011 (-0.064 to +0.042) at T 0.7 / 0-99: undetermined, not absent. It is +0.081 (0.032 to 0.138) at T 1.6 /
   0-31 and +0.100 (0.032 to 0.176) at T 1.6 / 0-99, where frequency alone is weakest. Inferred hypothesis: A adds
   most where frequency is least informative; the restriction to stored scores favours spellings that the forced pool
   also produced, so these values do not cover the missing pairs.

## 9. Ties, spellings, evaluation, transfer

- Ties (Proposed): equal A keeps greedy; frequency ties are broken as in d5d3c360; report the decisions settled by a
  tie (1.5% of scored pairs are exact ties in each run).
- Spellings (Fact): no merging; exact string per paper; L1-L4 with strict M (L1-L3) as a check. Codex's guard keeps the
  original answer when the project reader changes the count (35 papers at T 0.7 / 0-99, none for forced).
- Evaluation (Proposed): the sampled-source rule writes the same prediction format as starts_choice select runs, so
  analysis score_recognition_v1 scores it unchanged.
- Transfer (Fact): sampled pools exist only for Qwen3-32B on Paper Author; other models and PopQA would need new
  sampling and, for PopQA, the judge passes. Proposed: decide after the Paper Author result.

## 10. Smallest plan (Proposed, not decided)

| Step | What | Output |
|---|---|---|
| 0 | Write the rule once as code with tests: first-K counting, pairing, variants (i) and (ii), ties, guard | the prediction files; the slot counts of section 5 re-derived by code |
| 1 | CPU, all 9,108 papers: frequency and frequency + A within each source; the controls of section 8.1 | per rule: replacements, recovered, lost, kept perfect, Coverage, Recall, strict M, paired intervals by block |
| 2 | Variant (ii) on the stored-score pairs only, beside (i) | whether the absence rule explains the preservation gap |
| 3 | Only if Hana and Codex decide to score the missing slots (section 5 bounds): the same table on all pairs | the full within-source increment |

Where the code would live (Proposed, needs Hana's yes before any file is created): the rule in
core/src/shared_core/recognition/selection.py as one more policy, since starts_choice and gen_select both use it, and
a gen_select step that writes the first-K pool in the people-run format.

## 11. Tests the code would need (Proposed)

- First-K counting: sample indices below K only, at most once per sample, exact spelling.
- Variant (i) keeps an absent greedy name; variant (ii) treats it as frequency 0 and requires its score.
- Ties: equal A keeps greedy; frequency ties resolved as specified; deterministic order.
- Every score used is traced to its run; a key mismatch (prompt_sha256, model revision, template, labels) is refused.
- Read-back guard: names read back to the same count ("Jr" / "Jr.").
- Empty pool, non-name spellings, papers without greedy names.
- The score step reads the prediction file and reproduces one hand-checked paper.

## 12. What would overturn this

- Within a source, frequency + A minus frequency at the same placement control (section 8.1 a) is at or below zero
  with an interval that excludes zero: A's stopping decisions add nothing beyond frequency margins. An interval that
  includes zero leaves it undetermined.
- Variant (ii) does not lower made-up names against variant (i): the absence signal does not help the rule.
- The A increment found at T 1.6 does not appear at T 0.7 once the missing slots are scored.
- Decisions from mixed runs disagree with single-run decisions far more often than the 2.44% measured in section 4.

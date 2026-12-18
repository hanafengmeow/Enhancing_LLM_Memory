# Gen Select as a second candidate source: inputs, score reuse and landing (Claude, 2026-12-18)

Written by Claude (session paper-tools) at Hana's request, relayed by Codex on 2026-12-18, as one of three parallel
analyses. Codex owns the full comparison of generation sources and the final proposal; Antigravity owns the
low-frequency group. This note covers only the Gen Select side: what data exist, which recognition (A) scores can be
reused and how, what is missing, and the smallest way to run "frequency only" against "frequency + A" on ordinary
samples. Nothing here is decided. No code was written, no GPU or API was used, and no test-part label was read.
Measured numbers are in [2026-12-18_claude_gen_reuse.csv](2026-12-18_claude_gen_reuse.csv).

Labels as in docs/discussions/README.md: Fact (read or measured, with source), Inferred, Proposed (not decided).

## 1. The question this serves

Goal: use the model's own recognition to recover correct facts that greedy decoding misses, while keeping what greedy
already gets right, with a training-free rule that transfers across models and tasks. The rule under test (Codex,
2026-12-18, selection/discussion/INDEX.md "replacement"): start from the greedy answer; replace a greedy name by a new
one only if the new one is generated more often and its A score is strictly higher. Question for this note: does the
same rule work when the candidates come from ordinary sampling (Gen Select) instead of forced starts, and is the
recognition increment (freq + A minus freq only) present within each source?

## 2. Inputs that exist (Fact)

| Kind | Run | Content | Where |
|---|---|---|---|
| Samples, T 0.7 | gen_select sample/2026-10-29_qwen3-32b_t07-nocut-n100 | 9,108 papers x 100 samples, no top-p, 96 tokens | Hugging Face only (223 MB merged) |
| Samples, T 1.0 | sample/2026-11-01_qwen3-32b_t10-nocut-n100 | same, T 1.0 | Hugging Face only (257 MB) |
| Samples, T 1.3 / 1.6 | sample/2026-10-29_qwen3-32b_t13-nocut-n100, _t16-nocut-n100 | same | Hugging Face only (345 MB, 749 MB) |
| Groups, T 0.7 / 1.0 | group/2026-11-11_qwen3-32b_t07-nocut-n100-first100, _t10-... | per paper: people, each spelling with the sample indices it appears in; lists; rankings | local and Hugging Face |
| Groups, T 1.3 / 1.6 | group/2026-11-11_qwen3-32b_t13-..., _t16-... | same | Hugging Face only (217 MB, 282 MB); not fetched (laptop disk) |
| Old Gen Select choices | gen_select choose/2026-11-12_* (24 runs) | numbered multiple choice over the Top 30/50 names or lists | local |
| Forced-start pool, K 32 | starts_choice people/2026-12-09_qwen3-32b_starts-all-v3c | one option per spelling, `candidates` = forced paths holding it | local |
| Forced-start A scores, K 32 | starts_choice recognize/2026-12-17_qwen3-32b_binary-k32-v1-s1..18of18 | one row per (paper, spelling): score, prompt_sha256 | local |

Two different things are both called "Gen Select" and must not be mixed:
- The original Gen Select (2026-11): per temperature 100 samples, grouped into people, ranked by frequency or total
  probability, Top 30 or Top 50 shown as numbered options, the model picks numbers. It has no per-name A score.
- The equal-budget source proposed here: the first 32 samples (indices 0-31) of one temperature, so the budget matches
  forced-start K 32. The group files keep each spelling's sample indices, so the first-32 counts are exact (Fact).

Gen Select exists only for Qwen3-32B and only for Paper Author (Fact). PopQA has one smoke run
(popqa sample/2026-12-09_qwen3-32b_t10-n100-smoke200).

## 3. What the first 32 samples contain (Fact, all 9,108 papers)

| Source | Spellings per paper | Already A-scored in forced K 32 (exact paper + text) | Papers fully scored | Spellings that look like non-names |
|---|---|---|---|---|
| Gen T 0.7, first 32 | 131.2 | 12.9% | 46 | 1.1% |
| Gen T 0.7, first 100 | 363.1 | 8.5% | 28 | 1.2% |
| Gen T 1.0, first 32 | 156.8 | 6.5% | 17 | 0.7% |
| Gen T 1.0, first 100 | 466.5 | 4.4% | 6 | 0.7% |

Consequences (Inferred): scoring the whole sampled pool with A is a large GPU job (T 0.7 first 32: 1.19 million
spellings). The replacement rule needs only the greedy names and their challengers. Codex counted 22,796 such scoring
positions for T 0.7 first 32, of which 4,304 are outside the forced pool (selection/discussion/gen_overlap.csv); I did
not re-derive these two numbers, because the pairing rule is not yet written as code.

"Look like non-names" = more than five words, a digit, or one of the words the/and/of/is/are/not/paper/author. The
forced pool went through a Claude judge before options were built (starts_choice judge, names or names_plus_text
kept); the sampled pool did not. The non-name share is small but not zero.

## 4. Score reuse: key, noise and rule

Key (Fact): every A row carries prompt_sha256, the sha256 of the rendered prompt's token ids. It already encodes title,
year, candidate text, template and tokenizer. A reuse also needs the same model revision, chat template sha, label ids
and scoring code path; the run card records these.

Noise (Fact): the K 8 pool is a subset of the K 32 pool. For all 275,209 (paper, spelling) pairs in both, the prompt
sha256 is identical, yet the scores are identical for only 36.1%. 31.5% differ by 0.25 (one bf16 step of
log P(Yes) - log P(No)), 2.0% by 0.5 or more, at most 2.25. The two runs differ in commit (a5d0ed44 vs e8ee33ad, no
change on the scoring path), card (H200 NVL vs H200) and batch composition.

Rule (Proposed): reuse is a check, not a substitute. All scores that enter one replacement decision come from one run.
For the Gen arm, score every decision position (greedy names and challengers, about 22.8 thousand at T 0.7 first 32)
in one new run on one card type; this costs a small fraction of a pool run. Compare these fresh scores with the K 32
scores on the overlap and report how many decisions would flip; do not mix the two. The Forced arm keeps its K 32
scores, which already come from one run. Decisions with |delta A| <= 0.25 are reported separately as tie-prone.

## 5. Generation frequency is not comparable across sources (Fact and Inferred)

- Forced frequency = how many of the 32 forced paths (each with a distinct first token, then greedy) hold the
  spelling. Sampled frequency = how many of 32 independent samples hold it. They measure different things.
- A greedy name is strictly the most frequent spelling in 3,783 papers with Gen T 0.7, 2,968 with forced K 32; tied
  at the top in 767 and 667 (Fact).
- Counterexample (Fact, tune): 13 greedy names appear in at least 20 of 32 forced paths but in at most 2 of 32 samples
  at T 0.7, for example "Tetsuo Tsukiyama" (23 forced, 1 sampled) on "Development and clinical application of a new
  occlusal force ..."; none of the 13 is a true author. Repetition across forced paths can come from the shared
  greedy continuation, not from knowledge (Inferred).
- Therefore (Proposed): compare freq only against freq + A within each source; never compare counts or thresholds
  across sources. If a cross-source rule is ever needed, use ranks within the paper, not counts.

## 6. A greedy name missing from the pool is almost always wrong (Fact, tune papers only)

| Pool | Greedy names present | correct | Greedy names absent | correct |
|---|---|---|---|---|
| Forced K 32 | 6,727 | 148 (2.20%) | 1,553 | 5 (0.32%) |
| Gen T 0.7, first 32 | 3,943 | 144 (3.65%) | 4,337 | 9 (0.21%) |
| Gen T 1.0, first 32 | 2,313 | 137 (5.92%) | 5,967 | 16 (0.27%) |

Over all 9,108 papers (no labels), 82.0% of greedy names are in the forced pool, 51.7% in Gen T 0.7 first 32 and
30.8% in Gen T 1.0 first 32. So "greedy name absent" is half the names at T 0.7, not an edge case. The current rule
keeps an absent name; at T 0.7 that keeps 4,328 wrong and 9 right tune names.

Proposed: fix before any run which of two variants is the main one, and report both.
- (i) keep (current): an absent greedy name stays.
- (ii) zero support: an absent greedy name counts as generated 0 times; it can be replaced only if a challenger has
  higher frequency and a strictly higher A score. This needs an A score for the absent greedy name, so it joins the
  decision positions of section 4.
Caveat: section 6 used tune labels. Choosing (ii) because of it is a choice made on tune; it must be confirmed on
papers not used for that choice. Counterexample for (ii): "James C. Burnett", a true author of "Cenderitide:
structural requirements ...", is written by greedy, absent from all 32 samples and in 1 of 32 forced paths; (ii)
would let a better-scored wrong name replace him.

## 7. Ties, spellings, existing evaluation

- Ties (Proposed): equal A keeps greedy; equal frequency is broken by first appearance in sample order, as in Codex's
  validation; the number of decisions settled by a tie is reported.
- Spellings (Fact): no merging of spellings, exact string per paper, scored by the project matcher L1-L4 with strict
  M (L1-L3) as a check. The sampled spellings come from gen_select's grouping of raw samples, the forced ones from
  judged lists; Codex found 5 validation papers whose replacements changed count after the project's reader
  (for example "Jr" against "Jr."). Proposed: a test that the prediction's names read back to the same count.
- Evaluation (Fact): analysis score_recognition_v1 reads a select run's predictions (names per paper) and scores them
  with the panel. Proposed: the Gen arm writes the same prediction format, so the same scorer, matcher and Recall
  definition apply unchanged.
- Denominator (Proposed): predictions for all 9,108 papers; scores reported on tune (1,833) and build (3,446), with
  test (3,829) kept for a single confirmation once the rule is frozen.

## 8. Transfer (Fact and Inferred)

- Other models: Gen Select samples exist only for Qwen3-32B; a Gen arm for Qwen2.5-72B or Llama-3.3-70B needs new
  sampling runs (GPU).
- PopQA: only a 200-question smoke exists; a full PopQA Gen arm needs sampling of 14,267 questions plus the same
  judge passes as the forced pools. Proposed: decide after the Paper Author result.

## 9. Smallest plan (Proposed, not decided)

| Step | What | Output | Cost |
|---|---|---|---|
| 0 | CPU: write the replacement rule once as code with tests; build the first-32 view of Gen T 0.7; list decision positions for both variants (i) and (ii) | the position list; Codex's 22,796 / 4,304 re-derived by code | none |
| 1 | GPU: one recognition run that scores every Gen decision position, one card type | A scores for the Gen arm | small (about 23 thousand prompts, estimate) |
| 2 | CPU: four arms on the same papers: Forced freq, Forced freq + A, Gen freq, Gen freq + A; plus, within each source, frequency with the same number of replacements as freq + A | per arm: replacements, recovered, lost, perfect kept, Coverage, Recall, strict M; paired by paper | none |
| 3 | Replicate on Gen T 1.0 first 32; then 100 samples as an extra budget | the same table | small |

Where the code would live (Proposed, needs Hana's yes before any file is created, working.md): the rule in
core/src/shared_core/recognition/selection.py as one more policy, since both starts_choice and gen_select use it; a
gen_select step that writes the first-K pool in the people-run format and a recognize step for an explicit position
list.

## 10. Tests the code would need (Proposed)

- First-K counting: sample indices below K only, at most once per sample, exact spelling.
- Absent greedy name: variant (i) keeps it; variant (ii) treats it as frequency 0 and needs its score.
- Ties: equal A keeps greedy; equal frequency resolved by first appearance; deterministic order.
- Reuse refusal: a decision whose two scores come from different runs is refused.
- Read-back: the written names read back to the same count with the project reader ("Jr" / "Jr." case).
- Empty pool, non-name spellings, papers with no greedy names.
- The score step reads the Gen prediction file and reproduces a hand-checked paper.

## 11. What would overturn this

- Within the Gen source, freq + A minus freq only at the same number of replacements has a paired interval over 0 (by
  author block) that includes zero: A adds nothing there beyond replacing less.
- Fresh scores flip more than a small share of Gen decisions against the K 32 scores on the overlap: then A decisions
  are dominated by run noise, in both sources.
- Variant (ii) does not lower made-up names against (i) on papers not used in section 6: the absence signal does not
  transfer.
- T 1.0 reverses the direction seen at T 0.7.

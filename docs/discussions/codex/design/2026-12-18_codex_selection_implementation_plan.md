# Replacement with generation frequency and binary recognition

Proposed implementation contract, Codex, 2026-12-18 12:17 UTC, session 01a27bab-b929-7d12-b82e-f44e77df9e44.
Hana requested an implementation-ready design. This is a plan. No project code or model jobs belong to this review.

## 1. Question and decision

Can a model recover correct facts it did not volunteer while retaining correct parts of its first answer?
We test whether binary recognition helps decide **which** changes to accept when more than one generated
answer is available. The unit is a spelling for a paper and one short answer for a PopQA question.
No model updates, learned cutoffs, citation features or reference labels enter the policy.

The three independent reports are linked below.

1. [Full-paper evidence and controls](2026-12-18_codex_selection_evidence.md), Codex.
2. [Gen Select data and scoring audit](2026-12-18_claude_gen_reuse.md), research Claude.
3. [Low-frequency analysis](../../gemini/2026-12-18_low_frequency_selection.md), Antigravity.

The first implementation should reproduce the full-data offline comparisons, including failures.
Prioritize frequency proposals with a strict recognition check. Treat it as a hypothesis to test.
Compare ordinary sampling with Forced Start before investing in a more complex selector.

### What the evidence supports

[Archived replacement rows](selection_replay.csv) cover 17 Forced conditions, each with frequency
alone (freq) and frequency with recognition (veto). These are CPU replays from the 18 December
discussion, before any replication. N counts papers or qids. A change counts an edited item, and
replacements count slots. Hits are matched author positions or correct qids. Retained_pct divides
retained hits by Greedy hits. All d fields and net use Greedy as reference. The suffix pp denotes
percentage points. Lost_perfect counts previously perfect papers that became imperfect. Exact_net
is the change in PopQA exact matches. A blank is inapplicable.

Adding A reduced both recovered and lost hits in all 17 conditions. It improved project Recall in
8 of 8 paper conditions but increased accuracy in only 5 of 9 PopQA conditions relative to frequency.
On Qwen3-32B K32, it saved 218 paper matches and missed 119 recoveries on aggregate, a net gain of
99. On PopQA it saved 117 and missed 133, a net loss of 16. These are differences of totals.
Do not infer that the same correct answers were always preserved.

[New within-paper count controls](selection_count_control.csv) compare veto minus the first r proposals
by frequency, where r is defined below. Each condition uses all 9,108 papers. Changed papers and swaps
are common to both. Discordant edits count papers with different swaps. Discordant matches count
papers with different M. Only discordant edits require rescoring. The eight rows reproduce the
archived edit totals. Intervals use the block procedure in the evidence note, with papers in build,
tune, test order, seed 42 reset per row. Each interval is pointwise and exploratory.

The difference in project Recall is positive in all eight comparisons (+0.027 to +0.062 points).
Seven intervals exclude zero. Only three comparisons increase strict matches (L1-L3), one ties and
four decrease them. Retain L4 in the primary metric. Investigate which written forms explain the
difference before claiming more exact factual recovery. For Qwen3-32B K32 the smaller +0.051 point
contrast conditions on A's allocation of edits. Subtracting it from +0.416 cannot identify a causal
effect of doing fewer edits.

### New result after Claude's review

I tested Claude's proposal to give frequency the **same total number of edits**, without telling
it where A spends them. The [global control](selection_global_control.csv) sorts all proposals by
decreasing support gap, increasing incumbent support, lexicographic paper ID, then proposal index.
The CSV reports veto minus that control, using the same blocks and units as the within-paper table.
The last accepted gap and old support define the boundary. The next two columns count tied proposals
and how many were taken. The comparison is conditional on this deterministic tie order. Some ties
cover thousands of proposals. Randomize their order for sensitivity before drawing a firm conclusion.

All eight pointwise intervals for project Recall are above zero (+0.186 to +0.483 points for the
estimates). Strict matches increase in all eight. For Qwen3-32B K32, each rule makes 12,905 swaps.
Frequency edits 6,280 papers, hits 1,437 authors and gives 3.329% Recall. A edits 6,657 papers,
hits 1,581 and gives 3.709%. The difference is +0.380 points (95% interval +0.266 to +0.506).
When the frequency control also receives A's edit count for **each paper**, the difference falls
to +0.051 points. The strongest lead is deciding where to change the original response. The results
do not establish that A recognizes a specific author's connection to a specific title. Across all
rules compare the original perfect papers lost, even when aggregate project Recall rises.

### Review decisions

- Adopt Claude's global edit controls. Also retain the per-paper control. They answer different questions.
  For papers, take the total number of accepted proposals before parsing. Compare against that many
  proposals ordered by decreasing frequency gap, then increasing old support, then paper ID and
  pair index. Compare also against uniform draws without replacement at that total, using 100 draws
  from NumPy default_rng(42) on (paper ID, pair index) order. Apply the same parser guard to all,
  report realized edits and any shortfall. Repeat boundary tie ordering uniformly with the same seed and draw count.
  Report Monte Carlo dispersion separately from paper uncertainty.
- Keep absent Greedy names unchanged for v1. Claude's panel has 46,864 entries. The project reader
  gives 41,755. Use the latter exclusively. A separate absence test would assign zero support and
  rebuild the entire pairing, then recount the required positions. Do not extrapolate from panel counts.
- Use one scoring configuration for the comparison. Claude's 2.44% decision disagreement concerns
  173,321 possible higher-support pairs across runs. It does not estimate changes to actual answers.
  Check sign stability on the frozen proposal list. Avoid combining scores from different runs within a pair.
- Antigravity reported the same 34 frequency and veto rows (shared nonempty fields agree within 0.001). During review
  Antigravity corrected a mislabeled comparison between threshold selection and equal-size reranking.
  I checked all 24 full-data rows for A cutoff, A equal and frequency equal against the archived
  paper table. Recovered, lost, net, Coverage and Recall changes, perfect count changes and lost
  perfect counts agree within 0.001. On Qwen3-32B K8 the cutoff gained 1,072 matches and lost 126
  original perfect papers. Equal-size A gained 596 and lost 86. Keep both separate from replacement.
- The PopQA analysis shows
  why low support is an opportunity but also a risk. On Qwen3-32B K8, allowing a tied challenger
  with a score advantage of six (tie_veto_gap6) moves the net over Greedy from +122 to +198.
  On Llama-3.3-70B K8 it moves from +78 to +33. A fixed score gap does not transfer reliably.
  Keep the strict rule for this implementation. As a separate diagnostic, log the pool upper bound
  and observed changes by higher, tied repeated, tied singleton and lower support. For each correct
  reference missed by Greedy, count it once by its highest available support, reporting absent
  incumbents separately. Use labels only after prediction. Do not add another fallback to v1.
- Adopt Antigravity's concern about conditioning on A. The global budget also uses one aggregate
  count from A. Add a frequency-only curve at every possible integer gap (1 to the draw count)
  with the same pairs. Show all points bracketing A's edit volume. Choose no gap using outcomes.
  For sampling, show results on all proposals next to common-score overlap, with missingness by
  support. The global and within-paper diagnostics above extend the first single-model comparison.
- A frozen pairing can discard a candidate that could beat another incumbent. Report the number
  of vetoed pairs where either member has an alternative satisfying both inequalities. This uses
  the stored full Forced scores. It must not change predictions or enlarge the sampling score plan.
- An empty Greedy answer cannot recover anything under replacement. Measure empty answers separately
  from parse failures and report answerable cases in both. Defer Antigravity's proposed repeated
  candidate fallback (support at least two and A positive). Adding names introduces extra errors
  and a different length budget. If tested later, compare against support alone and abstention,
  including the increase in H. A positive A score is a preference for Yes, not a correctness guarantee.
- Treat the proposed topic and spelling explanations as hypotheses. The counterexamples do not
  identify a mechanism. Use the full available cohorts for fixed rules. No added title swaps,
  surname probes, per-model score margins or B overrides in this implementation.

### What to test if the strict gate misses most of the pool

First separate generation failure, an unreachable correct candidate, and a reachable candidate
rejected by A. This is an accounting exercise after scoring. For PopQA classify each Greedy miss by
the first stage that fails (no credited option, no comparable incumbent, proposed challenger not
credited, rejected, or recovered). For papers track matched gold indices before and after the
frequency-only and veto outputs. Also report the maximum one-to-one matches from the full pool
alone and from its union with Greedy. These are ceilings. Reassignment under L4 can change individual
match identities. Report aggregate M beside the sets. Never supply gold indices to the selector.

If correct singletons are often unreachable, evaluate the existing A signal on tied pairs before
testing new prompts. Freeze the highest-ranked non-incumbent by source order among equal-support
singletons per eligible original slot, without replacement. Require a single comparable incumbent
for PopQA. Keep this diagnostic separate from v1. Compare strict A preference to retaining the
incumbent and to a random switch at the same overall rate. Report recovered and lost, including
ambiguous or both-wrong pairs. An improved pair preference on a gold-filtered subset alone would
not justify changing the policy. A negative outcome rejects that tie rule, leaving other ways to
recover rare facts open.

## 2. Frozen comparisons

- The baseline for every condition is the same model's original Greedy output. Keep historical threshold,
  equal-size reranking, full-pool MC and Top-N Gen Select separate. None of those rules is an alias for A.
- Within each source, compare frequency replacement with the same proposals filtered by A. Use the
  same ordered pool, incumbent answer, output length, tie policy, reader, evaluation IDs and scorer.
- For papers, also take the first r frequency proposals per paper, where r is the number A accepted
  on that paper. This diagnostic knows how many edits A would make. It measures *which* pairs matter.
  It cannot serve as a standalone frequency baseline. If reparsing changes the count on either side,
  report both fallbacks. For the conditional contrast, retain Greedy on both sides on those papers,
  leaving the standalone rows unchanged.
- For PopQA one accepted edit already determines the answer. Instead compare against a policy with
  the same overall number of switches, prioritizing descending frequency gap, then smaller incumbent
  frequency. At the boundary use the exact expectation across tied proposals. Also compare within
  each (old count, new count) stratum using its accepted fraction. These are analysis-only controls.
  Keep all qids of a repeated text together. If sizes differ, use fractional *text selection probability*
  in the last tied group to match the expected number of qid edits. Never choose using correctness.
- Report separately the effect on each source, the difference of those effects, and each end-to-end
  comparison with Greedy. A difference between sources includes their extraction and prompt histories.
  Equal generation counts alone do not equalize tokens, compute, or the probability of each path.

### Data matrix

| Task | Source | Settings | Status at design time |
|---|---|---|---|
| Paper Author | Forced Start | K 8, 16, 32 per model with complete A scores | Local CPU replay first |
| Paper Author | Original ordinary samples | Qwen3-32B, 100 draws at each of 0.7, 1.0, 1.3 and 1.6 | Full frequency replay available |
| Paper Author | Same samples, equal-generation control | First 32 draws at each temperature, paired to Forced K32 | Full frequency replay available |
| PopQA | Forced Start | K 8, 16, 32 for each available complete model | Local CPU replay first |
| Other models and tasks | Ordinary samples | Same fixed policy, only where complete inputs exist | Missing runs stay pending |

Use all 9,108 paper IDs and 14,267 PopQA qids (13,068 texts). For the three models already examined,
treat all reported results as exploratory. Use the existing split fields for provenance. The previous
threshold procedure used validation labels. This rule uses none. Keep subsequent uninspected models
as replication and lock all settings before looking at them. Verify matched inputs per model, including
that model's own Greedy source. Do not substitute Qwen's baseline for another model.

## 3. Policy v1

1. Build a label-free record per ID with original answer, parsed incumbents in output order and candidates
   containing key, display text, source order and number of distinct generations supporting them.
   Never count an option twice within a generation. Use exact paper spellings, including initials.
   Ignore the people group during selection. For PopQA use the existing normal_form and merged
   candidate IDs. Keep the original answer when it has zero or several extracted answers, or its
   sole key is absent. Copy the complete original prediction on a keep, even if it is outside the pool.
2. Freeze the proposal list before reading A. Keep absent incumbents in place. Sort present incumbents
   by increasing support, later source position first on ties. Sort all non-incumbents by decreasing
   support, earlier position first on ties. Zip once. Require strictly higher challenger support.
   The remaining unpaired or tied slots keep their original values. PopQA uses the first highest-count
   challenger in stored option order. Sampling order is first retained sample index, then the serialized
   people and spelling traversal ordinal. The Forced source uses option order.
3. Frequency accepts all proposed pairs. Frequency plus A accepts only when the stored challenger score
   strictly exceeds the incumbent score. A equals l_yes minus l_no from the two fixed label continuations.
   An exact tie keeps the incumbent. Do not round, set a learned threshold, sum generation probabilities
   with scores, or seek another challenger after a rejection. Log small score gaps for a stability check.
4. Apply accepted replacements simultaneously in original slot order. Join paper names with a semicolon
   and one space. Reparse paper outputs with
   shared_core.authorship.metrics.answers.read_names and finish reason stop. If the number changes,
   retain the entire Greedy answer and log the original proposal and failure. Record any text changes.
   Do not collapse variants by person. Empty pools and empty Greedy stay unchanged and remain scored.
5. Distinguish absent incumbent, no proposal, failed score binding, veto, accepted and parse fallback.
   Missing or nonfinite required scores fail a formal A run. A restricted overlap diagnostic may compare
   both methods on the same subset of pairs, preserving all other slots and all evaluation IDs.

Worked example. Suppose Greedy gives A and B, seen once and three times. C occurs five times and D
twice. The only eligible pair is A to C. With recognition scores 4 for A and 3 for C, frequency swaps
them and the A rule keeps both original names. D never displaces B. The evaluation sees the outputs
only after the two rules have finished.

## 4. Score plan and costs

The [scoring inventory](selection_positions.csv) counts both ends of strict proposals before any
reader fallback. Each row adds a temperature and a draw budget to the union in file order. Keys are
(paper_id, exact spelling) in a single fixed model and binary template. Counted on the four group
runs and the Forced 32 pool in the evidence note. These are positions, not tokens or elapsed time.

- With 100 ordinary draws at 0.7 there are 33,764 positions. The first 32 draws alone require
  22,796. Their union has 39,989. Across four temperatures and both draw budgets it is 61,552.
- Adding all 45,586 Forced 32 positions gives **85,631 distinct keys**. Of the sampling keys, 15,405
  are missing from the old Forced pool. The missing-only number understates the cost of a clean comparison.
- For the main source comparison, plan one common scoring pass over the deduplicated union of required
  positions, keeping both members of every comparison on one model revision and scoring configuration.
  Keep the prior Forced results as an independent reproduction check. Do not mix a fresh challenger with a
  cached incumbent. Full Gen plus A is pending. The historical Top-N MC scores cannot fill these entries.
- Before any new inference, render and bind the exact prompt-token digest, model revision, tokenizer and
  template, label IDs, numeric precision, scoring version, run and shard provenance. Reuse identical prompts
  only within that contract. Refuse duplicate/conflicting keys, unknown shards and missing rows. Check
  shared decisions across repeated scoring, log both signs and ties, and report changed decisions and
  resulting metric differences. The design does not authorize job submission.

## 5. File boundaries and ownership

Proposed locations relative to each package. Keep existing commands and run formats readable.
Use the framework's run cards, input hashes, completion checks, atomic writes and separate run IDs.

| Owner | Location | Responsibility |
|---|---|---|
| Research Claude, test writer first | core/tests, starts_choice/tests, gen_select/tests, popqa/tests, analysis/tests | Red tests for the contract and compatibility |
| Research Claude, implementation | core/src/shared_core/recognition/replacement.py | Pure proposal and decision functions shared by both tasks, no I/O, labels or model loading |
| Research Claude, adapters | starts_choice/src/starts_choice/select and popqa/src/popqa/select | Map source pools and original answers into the shared record, preserve legacy rules |
| Research Claude, sample adapter | gen_select/src/gen_select | Read the group runs and export ordered spelling counts for each draw limit |
| Research Claude, paper inputs | starts_choice/src/starts_choice/recognize | Read a versioned position manifest, reuse existing binary prompt and scoring path |
| Research Claude, readers | analysis/src/analysis/score/sources and popqa/src/popqa/evaluate | Validate replacement predictions and pass them to the unchanged task scorers |
| Antigravity | Independent review | Recheck low-support strata and counterexamples against frozen outputs |
| Codex | Design and acceptance | Check source bindings, numerical parity and experimental interpretation after Claude's internal review |

Each experiment imports itself and shared_core only. Exchange data through validated run references,
never cross-import experiment modules. Use a versioned sample export with file hashes and upstream
run IDs. Register a new stage only when needed by the framework. Bind configuration in each experiment's
config/experiments, with explicit policy, source reference, K or draw limit, temperature where applicable,
model, original-output reference, tie rule, score binding and parser version. No per-model code branches.

The existing recognition_select reader assumes all selected IDs are pool members in option order.
A retained name may be absent, and replacement preserves original slot order. Provide a separate
versioned prediction reader. A retained slot binds to its original position, a replacement to the
source candidate. Preserve original text and finish reason, before/after keys, support, proposal index,
both score references, decision reason, serialized output and fallback. A PopQA keep must retain every
original answer and the answer-channel semantics. Apply the rule once per text, then restore every qid. Never
fabricate an option ID, fitted tau or fold to satisfy an older schema.

## 6. Tests, results and stopping criteria

- Test before implementation. Fail on altered pool or input digest, model mismatch, incomplete shards,
  conflicting spelling keys, out-of-scope score reuse, wrong model's Greedy and nonfinite scores.
  Change reference labels without changing any prediction. Check first 32 versus all 100, repeated
  sample indices, ties, absent names, reversed names, Jr punctuation, duplicates, abstentions and
  repeated PopQA texts. Preserve the original metrics and legacy selectors.
- For acceptance, reproduce the complete Qwen3-32B rows in the evidence note, including
  35 size fallbacks at 0.7 with 100 draws, 6,657 changed papers and 12,905 swaps for Forced 32 plus A.
  Reconcile any discrepancy before expansion. Log per-run prompt counts and token cost separately.
- Score papers with one-to-one L1-L4 matches. Report strict L1-L3 matches, Coverage, project Recall,
  M, H, retained, recovered, lost, total perfect and retained perfect. Report per-paper changes by citation
  bin. Report PopQA project accuracy by qid, exact-match sensitivity, relation and support. Report
  gains and losses with paired block intervals (paper author blocks, PopQA subject/text components).
  Report all settings. The main tasks use different endpoints.
- Require a gain over Greedy and report the extra effect over frequency separately. Do not claim
  better recognition from fewer edits alone. If the paired interval spans zero, leave the effect
  unresolved. If a stronger standalone frequency rule wins, report it. If gains vanish on strict matching
  or original perfect outputs deteriorate, show the tradeoff. Evaluate transfer with the same rule,
  including contradictory model results. No test-time reference access or held-out tuning.

The first implementation deliverable is a tested CPU replay with diagnostic controls and an audited
position inventory. Full scoring is a separate step after review.

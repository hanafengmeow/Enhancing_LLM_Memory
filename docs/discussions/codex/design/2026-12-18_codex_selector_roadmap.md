# Selection research handoff · 2026-12-18

Proposed research plan and exploratory results. Read the [selection implementation plan](2026-12-18_codex_selection_implementation_plan.md) for the separate production pipeline. The local dashboard, analysis index and formal scores live in the method-v4 worktree under `selection/dashboard.html#roadmap`, `selection/discussion/INDEX.md` and `selection/results.csv`. The tables below make this handoff usable without those files.

## Read first

The goal is higher factual recall across tasks and models while retaining correct Greedy answers. Train and select on Paper Author only. PopQA is now an exploratory transfer dataset because its results have informed design. Preserve unseen tasks for confirmation. No new experiments have been launched as part of this handoff.

Open the roadmap, progress table and 14-condition comparison before proposing changes. Compare methods on the same IDs, splits, model, K, candidate spellings and Greedy source. Keep different spellings separate. Score with the project matcher through L4. Report L1–3 separately. Never load unscored test labels during development.

## Prior evidence

- G0, A, B. Qwen3-32B K8 PopQA, 14,267 question IDs. Greedy 3,159 correct. Pool ceiling 4,897. A selected the top Yes/No log ratio and recovered 588 while losing 672. B selected by group vote and recovered 597 while losing 592. See results.csv, scope all.
- F, RGR, T. Local files `selection/discussion/rgr_replay.csv` and `selection/discussion/recognition_increment.csv`. Require higher frequency and a higher A score for RGR. On PopQA, preserve a multi-answer or unmatched Greedy response. The tie-only A gap of six is a historical exploration. Keep it separate from RGR.
- Source runs below are under the sibling worktree carbon-selector/experimental/data/runs. The first two studies have different splits. Their absolute scores cannot establish the effect of a model change.

## V1

Run learned_revision/2026-12-18_qwen3-32b_qwen3-k32-v1. Legacy build 3,446 and validation 1,833. In the fixed-pair Qwen3-32B K32 comparison RGR reached 3.343% Recall and logistic_strict_freq_full_tuned reached 3.354%. Archive this split separately.

## V2

Run learned_revision_gen/2026-12-18_qwen3-32b_c502030-qwen3-k32-v1. Results commit 03b71c73. Check run.json, events.csv, summary.csv, transfer.csv, contrasts.csv and per_paper.jsonl.gz. Manifest selector-signals/experimental/config/citation_502030_v1.csv. Keep 4,554 build, 1,821 validation and 2,733 test papers separate. The new test includes IDs used in earlier exploration. Report this exposure.

The reference model is recall_ridge__rem_unlocked__tuned. Train on Qwen3-32B K32 build. Predict per-swap change in mean paper Recall using 22 base, 19 path and 17 span features. Top ten non-incumbents by frequency, path probability sum, A and option ID. Allow equal frequency, use one-to-one matching with a keep option. Source threshold −0.005. Keep the zero threshold control. Validation outputs reconstructed exactly for both versions. No B votes entered this model.

Of 121,179 training pairs, 2,985 improve matches and 1,998 hurt. The remaining 116,196 preserve the count. They may still contain useful information. Sample dependence matters. The five paired Recall estimates favor Ridge over RGR, four nominal intervals exclude zero. The Qwen2.5 interval crosses zero.

## X1

Offline transfer. Use method-v4/popqa/data/runs, original PopQA question IDs, starts-all answer shards, starts-first8, starts-first16 and starts-all2 merged options, binary v1 scores and evaluated Greedy answers. Match by question and option identity, validate text and preserve source order. Restrict substitutions to a single comparable Greedy answer. Adapt the span extraction to answer text. Audit alignment and missingness before claiming equivalence to paper names. The dashboard stores aggregate observations only. There is no published prediction run for X1–X3.

## X2

K32 RGR-only recoveries by model, in order Qwen3-32B, Qwen2.5-72B, Llama-3.3-70B. Retained wrong Greedy 165/98/176. Selected another wrong answer 34/23/21. Absent challenger 0/0/0. These are model-question events, not independent questions. This identifies the decision stage but does not establish which feature caused the failures.

## X3

Lock RGR swaps. For papers remove occupied slots and used challengers from the original Ridge matching problem before solving the residual assignment. On PopQA use frozen Ridge when RGR keeps Greedy. See the 14 conditions on the dashboard. Paper values are mean M/(T+H). PopQA values are recovered minus lost relative to Greedy. Additional gains and losses compare X3 to RGR.

This improves all 14 point estimates over RGR but loses 15–36 additional correct answers per PopQA condition and trails standalone Ridge in all five paper conditions. No significance claim. In a matched extra-edit comparison against A-gap ranking on RGR-kept questions, Ridge won eight and tied one. The more restrictive highest-frequency tie comparison gave mixed results. Repeat both controls with fixed proposal sets before attributing improvements to learning.

### PopQA · net correct answers above Greedy

Each condition uses the same 14,267 question IDs. Added recoveries and added losses compare X3 with RGR. Their difference equals the net increase over RGR.

| Model | K | RGR | Ridge | X3 | Added recoveries | Added losses |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-32B | 8 | 122 | 137 | 208 | 101 | 15 |
| Qwen3-32B | 16 | 209 | 166 | 266 | 68 | 11 |
| Qwen3-32B | 32 | 280 | 217 | 321 | 58 | 17 |
| Qwen2.5-72B | 8 | 57 | 99 | 119 | 98 | 36 |
| Qwen2.5-72B | 16 | 122 | 106 | 152 | 62 | 32 |
| Qwen2.5-72B | 32 | 162 | 128 | 182 | 49 | 29 |
| Llama 3.3-70B | 8 | 78 | 62 | 109 | 58 | 27 |
| Llama 3.3-70B | 16 | 139 | 83 | 164 | 43 | 18 |
| Llama 3.3-70B | 32 | 213 | 125 | 235 | 39 | 17 |

### Paper Author · validation mean Recall (%)

Each row uses the same 1,821 validation papers. Compute M/(T+H) per paper, then average.

| Model | K | RGR | Ridge | X3 |
|---|---:|---:|---:|---:|
| Qwen3-32B | 8 | 3.232 | 3.836 | 3.753 |
| Qwen3-32B | 16 | 3.487 | 3.993 | 3.784 |
| Qwen3-32B | 32 | 3.651 | 4.124 | 3.738 |
| Qwen2.5-72B | 32 | 5.868 | 6.140 | 6.004 |
| Llama 3.3-70B | 32 | 5.886 | 6.204 | 6.152 |

### Implementation boundaries

Agree on one input contract before parallel development. Keep all runs under experimental. Use a stable key containing split version, model revision, K, paper ID, incumbent slot and original candidate ID. Reject duplicate or mismatched IDs. The V2 source implementation and input snapshots live in the local carbon-selector worktree. Check their availability before assuming a clean checkout contains them.

Start with local CPU and saved outputs. Measure elapsed time and peak memory on one fold before parallelizing. No cloud provisioning, data transfer, GPU submission or test scoring is part of this handoff. Separate data and objective changes from feature changes. Write tests first, use independent code review and keep experiments out of the formal pipelines.

## Next experiments · proposed

1. V3-A. Keep the V2 feature set fixed. Separate paper weighting, class weighting, hard examples, K pooling and source model pooling. Compare change in matches, change in Recall and recovery/loss probabilities. Keep all versions of each paper and author block in the same fold. Leave out entire models for model transfer.
2. V3-B. Keep samples, objective and proposal rules fixed. Audit B first. Evaluate vote rate and position variation, A/B agreement, frequency and score ranks, margins, distribution entropy, prefix stability, path/token summaries and existing rule decisions. Use only prefixes available at inference K. Treat reverse scoring, hidden states and temperature samples as optional research inputs with independent availability and cost checks.
3. V3-C. Cross old/new data with old/new features. Hold the pairing and edit budget fixed. Compare linear, tree, small MLP and ranking candidates. Keep a matching rule-only control and a frequency+A-only control. Compare lost, recovered, net, perfect retention, Coverage, Recall and citation bins including high-citation damage.
4. S. Proceed only if first-stage errors differ usefully. Use author-block out-of-fold predictions as second-stage features and true source labels as targets. Fit transformations and any balancing inside the folds.
5. AB. After selecting a candidate on source validation, remove one component at a time and refit. Distinguish inference masking from retraining. Freeze the simplest supported method before GEN. Evaluate untouched TriviaQA, EntityQuestions and QAMPARI with dataset-specific scoring. Report paired uncertainty and changes in edit count.

## Acceptance checks before a result enters the roadmap

- Record source IDs, hashes, code version, K, model, prompt, Greedy origin, split and eligible counts. Check B vote denominators, missing groups, invalid parses, tokenizer boundaries and candidate joins. Missing scores must stay missing.
- List requested, available, computed and fitted features separately. Capture ordered names and a hash directly at fit and predict, transformed dimension, missing rates, variance, dropped columns and reasons per model/K. Fail on accidental gaps, duplicated columns, mismatched order, target labels or forbidden future prefixes. Verify a known fixture reaches the estimator.
- Save fold IDs, predictions, feature manifest, fitted preprocessing and weights, random seeds and per-example changes. Independently reproduce totals and verify recovered minus lost. Keep smoke, partial runs, CPU exploration and formal scores separate.
- Update researchLog, studyRows and paperStudy in dashboard.html together with the evidence here. Keep IDs stable and pending results null. Update the research date and milestone text. Ordinary results.csv imports refresh only the formal views. Never mix the old split into new results.

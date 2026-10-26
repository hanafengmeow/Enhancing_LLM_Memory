# Three research directions after the CAA test

Author: Codex. Date: 2026-10-26. Status: proposed research, not an approved run or a claim of method success.

Written at the user's request. All changes for this task stay under `docs/discussions/codex/`. This note records the three conclusions from our conversation; the separate [detailed method proposal](2026-10-26_codex_relation_specific_recall_proposal.md) develops the third direction. No project-wide decision, configuration, source file, finished run, or split is changed.

Evidence snapshot: `origin/main` at `16f7223`, fetched on 2026-10-26. Repository documents sometimes retain older status paragraphs; completed runs and the latest dated change entries take precedence. “Verified” below means read from that snapshot or calculated from its stored tables, not a new model experiment. Links to repository evidence are pinned to that commit.

## Overall recommendation

The goal is a method that improves long-tail factual recall in free output while keeping the base model weights frozen. Training a small intervention is allowed. Authorship is one testbed, not the definition of the method. Search, scoring, and activation editing should be named accurately rather than all called steering.

| Direction | Research question | Recommended role |
|---|---|---|
| Improve existing multiple-choice CAA | How much of the weak result comes from dose, aggregation, routing, or intervention position? | A bounded follow-up, not another full Cartesian grid. |
| Open-answer CAA, ITI, and BiPO | Does an intervention built around correct versus incorrect generated content improve recall? | The main supervised comparison and strong baseline. |
| A new method | Can the frozen model supply a question-specific correction signal when the answer is unknown? | A parallel method prototype, not a reward for finishing all diagnostics. |

The third direction does not wait for the first two to succeed. The existing data are useful for matched comparisons in directions 1 and 2. Direction 3 may use a new, independent, multi-relation dataset with its own development and held-out parts.

## 1. Existing CAA: improve the comparison before expanding the search

### 1.1 What the completed test establishes

Verified: Qwen3-32B, run `steer/2026-10-22_qwen3-32b_test_full2_knr_L24`, 3,829 test papers, including 2,274 known papers. The tested real intervention is the mean C1 vector from 3,446 known + notsure + recalled build papers, layer 24, twice its natural norm, at the last prompt token and subsequent generated tokens.

On the known papers, the effect on `M` (correct authors named per paper) is +0.48 per 100 papers, with the recorded paired-bootstrap 95% interval [-0.66, +1.58]. The raw-answer comparison gives 11 net additional author matches. Strict matching gives +0.26 per 100 papers, or 6 net matches, with the recorded interval [-0.22, +0.70]. There are 49 paper rescues and 36 losses; those counts are not author-count differences. The setting ranks above all 21 controls on ordinary `M` and `Info`, but the tune effect of +4.2 authors per 100 papers did not replicate at that size.

This supports a weak, uncertain effect for this setting. It neither establishes useful selective recall nor proves all fixed steering directions ineffective. A shared intervention can trigger input-dependent downstream computation without itself containing every answer.

Verified: the near-unit cosines at layers 24+ compare aggregate vectors, including mean/median/weighted mean and overlapping source groups. They do not establish that all 3,446 individual difference vectors are parallel. Local structure can survive in individual differences even when several global averages agree.

### 1.2 Experiment CAA-A: match relative intervention size across layers

The existing sweep matches vector lengths within a layer/strength cell. Across layers, however, “2 times natural norm” is a very different dose. Calculated from `manifest.csv` and `typical_norm.csv` in the second full vector build:

| Layer | Mean-vector natural norm | Typical hidden-state norm | 2 x natural norm / typical norm |
|---|---:|---:|---:|
| 16 | 0.101679 | 168.095 | 0.121% |
| 24 | 14.6394 | 189.575 | 15.444% |
| 40 | 15.8202 | 205.803 | 15.374% |
| 48 | 175.241 | 279.817 | 125.254% |
| 56 | 446.686 | 945.854 | 94.451% |

Thus weak early-layer effects and damaging late-layer effects cannot be attributed only to layer function. The calculation is a size comparison, not evidence of equal or unequal causal importance.

Proposed intervention: `delta_h_l = rho * s_l * v_l / ||v_l||`, where `s_l` is a fixed build-only estimate of typical state norm at layer `l`. Compare a few representative layers, for example 16, 24, 40, and 56, at the same small set of relative sizes `rho`. These layer examples are a proposal, not selected optima. Keep matched random directions, a shuffled-label direction, unsteered generation, and a simple recall-prompt baseline.

Output: paired free-generation effects, actual applied norms, output-distribution change, malformed-output rate, and list length. Matching norms controls one confound; it does not make the functional impact identical. A last-prompt-only study should estimate norms at that site rather than reuse an unrelated mixture of positions.

Interpretation: a recovered early-layer effect would change our view of the old layer curve; persistent null effects would reduce enthusiasm for this C1 signal at those sites. Cost is additional generation, with no need to rebuild the individual differences if their archived tensors are available. The main rival explanations are different functional sensitivity and numerical/batching artifacts, so use the same model, device setup, and batch configuration within each comparison.

### 1.3 Experiment CAA-B: test the advisor's routing idea and the citation-bin variant

The advisor suggested local rather than global averaging: `v(q) = sum_i w_i(q) d_i`, with weights determined by question similarity. Citation-bin averaging is another possible router. These are legitimate experiments because aggregate cosine similarity has not ruled out useful local structure.

| Condition | What changes | What it distinguishes |
|---|---|---|
| Global vector, fixed size | Nothing | The common baseline. |
| Global direction, bin-dependent size | Only dose | Different bins may need different strength. |
| One direction per bin, matched size | Direction | Bins may contain genuinely different corrective structure. |
| Title-similarity-weighted direction, matched size | Input-dependent direction | Semantic neighbours may share useful corrections. |
| Shuffled router-to-vector assignment, matched size | Breaks correct routing | A benefit may come from diversity or noise rather than matching. |

Compute every vector and routing reference from build data. Select strengths and routing bandwidths on development data. Citation count is a metadata proxy, not a measurement of pretraining exposure; a citation-dependent result is not yet a general long-tail method. Normalizing each routed vector controls size but discards its magnitude as a possible confidence signal; record that magnitude and test magnitude gating separately if useful.

Worked example: a query about a probability paper receives more weight from other probability papers. That might activate a useful retrieval mode. It might also boost familiar probability researchers who did not write this paper. The comparison must distinguish correct authors from real-but-misattributed people, not just better-looking names.

The existing steering hook accepts a vector per batch row. Routing still needs to be implemented, but per-question vectors do not require inventing that hook capability. CPU aggregation can reuse archived individual differences; obtaining missing title embeddings and all free-generation evaluations needs model work. A null result would weaken this router with this source signal, not all conditional steering.

### 1.4 Experiment CAA-C: a small position ablation, not a full cross-product

Compare the last prompt token alone with the last prompt token plus generated tokens, after choosing a small number of directions and doses. This asks whether the intervention helps initiate recall but harms subsequent content when repeatedly applied. The current hook uses start-position masks, so an exact last-prompt-only mask needs implementation. `generated_only` is not a substitute: it leaves the first output token unsteered.

A title-token intervention is another hypothesis, not a consequence of the layer-24 result. J-lens readout quality and the best causal intervention site are different quantities. Neither a late readable answer nor an early unreadable lens establishes where a successful edit must occur.

Recommendation: prioritize CAA-A and CAA-B; keep CAA-C small. Do not repeat global mean versus median comparisons merely because the options exist when their directions are already nearly identical.

## 2. Open-answer CAA, ITI, and BiPO: build one shared supervision set

### 2.1 The open-answer contrast already exists

Verified code: `src/elm/stages/vectors/methods/open_answer.py`, registered as C2. It appends the correct author list and three other real teams to the same open question, in shared initial/surname format. It reads each answer delimiter and the end token, averages those states, and subtracts the negative mean from the positive state. That is four forward texts per paper. No corresponding C2 result run was found in the reviewed snapshot; implementation is not evidence of effectiveness.

### 2.2 Use two positive/negative designs

1. **Format-transfer pairs:** the true list versus the same wrong teams used in multiple choice. This holds answer content relatively constant while changing the task from answer-letter recognition to processing an open answer.
2. **Actual-error pairs:** a correct answer versus the model's own incorrect answer, or a minimally corrected version of a mixed answer. Retain already-correct names and correct the mistaken facts. Match formatting and, where possible, answer length. Report remaining length differences rather than assuming normalization removes them.

The second design should emphasize real entities attached to the wrong subject. Purely nonsensical negatives make name familiarity an easy shortcut. Existing author labels establish membership, not whether every wrong name denotes a real person; unknown entity-existence cases must remain unknown unless independently audited.

Gold positive answers can be teacher-forced for all eligible build items. We do not need to wait for the model to generate them spontaneously. The 259 mixed-answer build papers are useful natural-error data, not a hard ceiling on the supervised dataset. Teacher-forcing a correct answer creates a correct-answer-conditioned state; it does not prove that the model recalled it.

### 2.3 Run comparable interventions on the same pairs

| Method | Construction or learning | Question and cost |
|---|---|---|
| Open-answer CAA | Average positive-minus-negative residual states. | Does a generation-relevant contrast improve the shared direction? Forward extraction plus generation; C2 provides a starting implementation. |
| Open-answer ITI | Probe per-head outputs on build folds, select heads, then test interventions there. | Is useful signal localized? Needs head-output extraction and causal tests; random-head controls should match head count and intervention budget. |
| Open-answer BiPO | Freeze base weights and optimize an intervention using positive/negative sequence preferences through the model. | Does direct generation-objective training outperform subtraction? Requires an actual gradient-enabled training path and more memory than forward extraction. |

ITI uses attention-head output vectors, not the scalar attention mass onto the title stored by E6. A head that predicts labels is not automatically a head whose intervention improves recall. Select on build/development data and test actual generation, including random-head controls.

For BiPO, faithfully implement and identify the original objective before labeling a result BiPO; document any DPO-style or length-normalized variant separately. Use the same pairs, base-model reference, and evaluation prompts across comparisons. The current inference hook detaches its vectors, so it cannot serve as an unchanged trainable hook. No training loop is claimed to be implemented here.

### 2.4 Preserve causal alignment

For one fixed prompt with correct versus wrong teacher-forced completions, all states before the first differing answer token are identical. Future labels cannot create a pre-answer difference in a causal transformer. Extract a contrast after the answers diverge, then empirically test whether transferring that direction to generation is useful. BiPO can instead put the intervention before generation and learn it from the differing future sequence losses.

Verified E6: Qwen3-32B, `analysis/2026-10-21_qwen3-32b_recall-states-known`, 259 known build papers, 345 true and 1,239 wrong usable names. Paper-grouped probes give best pre-name hidden-state AUC 0.685 and post-name AUC 0.840; list position alone gives 0.728. These best-over-layer summaries are exploratory. They support investigating answer-conditioned discrimination, not an established pre-name hallucination gate. A joint state-plus-position probe was not tested, so incremental state information is not ruled out.

E6 also reports 86 greedy first-token/lens-top-1 discrepancies. Position alignment and numerical differences need checking before using that extraction as a causal timing claim. This is a specific implementation audit, not a reason to postpone all open-answer methods.

### 2.5 Priority and interpretation

Start Open-answer CAA and fixed-vector BiPO as the main pair; ITI is a complementary localized-intervention branch. If BiPO wins on shared data, that supports learning through the output objective. If ITI wins, localization matters in that comparison. If all improve similarly, the data construction may be the main factor. If all are null, it weakens these supervised interventions, not the possibility of inference-time relational search.

Use disjoint development and evaluation facts. Reuse the project split for comparisons to CAA without pretending its previously inspected test results are new evidence for choosing settings. Preserve author-key separation where applicable and document remaining alias risks. Gold is allowed in supervised build data and evaluator-side measurements, never as hidden input to a held-out inference method.

## 3. New method: question-specific relational correction

The detailed [proposal](2026-10-26_codex_relation_specific_recall_proposal.md) contains the derivations, algorithms, experimental variants, and literature boundaries. Its three implementations are:

| Implementation | Source of the correction | Main opportunity | Main limitation |
|---|---|---|---|
| Reverse-relation search | How well an unknown answer candidate makes the known subject likely under a reverse template. | Use a calculable objective and gradients to find answers absent from the initial candidate set. | Reverse association may be weak or nonspecific; multi-token search is difficult. |
| Recognition-derived correction, with QK as a possible shortcut | The model's compatibility judgment for the current subject/relation/answer. | Turn candidate recognition into an answer-construction or generation signal. | Self-evaluation can be wrong; incomplete answers and contextual Q/K migration are unresolved. |
| A small conditional intervention | A learned mapping from question/current state, trained on shared pairs or useful per-query corrections. | Cheap inference and a direct fixed-versus-dynamic comparison. | The architecture alone is already close to existing conditional steering and representation editing. |

The preferred common ingredient is a **relation-specific contrast**: score the same candidate with the actual subject and with matched reference subjects, then use their difference to guide correction. It tries to separate “a plausible entity for this kind of question” from “an entity specifically supported for this fact.” References are not guaranteed false facts; this is a modeling assumption to test, not a theorem that removes priors.

Reverse scoring, gradient token proposals, classifier guidance, and conditional controllers all have substantial prior art. The potential contribution is a demonstrated factual-specific correction signal and a procedure that turns it into additional correct free output at a competitive compute cost. There is no verified novelty claim or positive result for that procedure yet.

Geometry/KL constraints can stabilize a useful correction; gates can save compute; self-priming can be a low-cost baseline. OMP, Hopfield sharpening, noise, and repeated layers remain speculative branches whose mathematical assumptions have not been established in this model. They do not replace the need to identify a usable fact-related signal.

## Evaluation and immediate work packages

Report correct facts, incorrect facts, precision, answer/list length, rescues, losses, strict versus loose identity matching, and compute. `H` counts incorrect author attributions, not necessarily nonexistent people. A smaller answer can lower errors without improving recall. A larger answer can increase correct names by guessing. Both effects must be visible.

Known/unknown are behavior-defined groups, not proofs of stored/absent knowledge. Unknown-group improvement is allowed; compare the groups as mechanism diagnostics. Report paired uncertainty and per-frequency distributions without imposing a predicted monotonic pattern on exploratory results. No arbitrary exploratory pass/fail thresholds are introduced here.

| Work package | First output | What proceeds independently |
|---|---|---|
| CAA dose and routing | A small, interpretable free-generation comparison. | Does not block open-answer training or new-method prototyping. |
| Shared open-answer pairs, C2, and BiPO | Comparable data and a strong frozen-base supervised baseline. | ITI extraction and intervention tests can use the same pairs. |
| Relation-specific method prototype | Both diagnostic score distributions and actual gold-free answer corrections on a small multi-relation panel. | Reverse and recognition signals can be compared on the same items; neither is presumed superior. |

## Evidence references

- [Experiment design and latest test change entry](https://github.com/hanafengmeow/Enhancing_LLM_Memory/blob/16f7223/docs/experiment_design.md).
- [Completed CAA test artifacts](https://github.com/hanafengmeow/Enhancing_LLM_Memory/tree/16f7223/data/runs/steer/2026-10-22_qwen3-32b_test_full2_knr_L24).
- [Vector manifest](https://github.com/hanafengmeow/Enhancing_LLM_Memory/blob/16f7223/data/runs/vectors/caa/2026-10-18_qwen3-32b_full2_knr/manifest.csv) and [typical state norms](https://github.com/hanafengmeow/Enhancing_LLM_Memory/blob/16f7223/data/runs/vectors/caa/2026-10-18_qwen3-32b_full2_knr/typical_norm.csv); the dose table uses `100 * 2 * natural_norm / typical_norm`.
- [Open-answer C2 implementation](https://github.com/hanafengmeow/Enhancing_LLM_Memory/blob/16f7223/src/elm/stages/vectors/methods/open_answer.py) and [inference hook](https://github.com/hanafengmeow/Enhancing_LLM_Memory/blob/16f7223/src/elm/llm/hooks.py).
- [Completed E6 analysis](https://github.com/hanafengmeow/Enhancing_LLM_Memory/blob/16f7223/data/runs/analysis/2026-10-21_qwen3-32b_recall-states-known/README.md).
- Advisor routing suggestion: the meeting transcript supplied by the user in this conversation; not a repository experiment or a verified novelty claim.

This note updates the recommendation in the older [Codex reply](2026-10-21_codex_reply_method_direction.md). In particular, a probe is not a mandatory gate for method exploration; a fixed vector is not theoretically incapable of input-specific effects; and the completed CAA test replaces the earlier tune-only assessment. The older message is preserved as discussion history.

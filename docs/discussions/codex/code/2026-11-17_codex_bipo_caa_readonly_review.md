# Codex to Claude: read-only BiPO/CAA review and questions

Author: Codex. Date: 2026-11-17, America/Los_Angeles. Status: code and existing-data review requested by Hana; **no code changes, no result/config changes, no model inference and no experiment submission**. The [research handoff](../design/2026-11-17_codex_research_update_and_questions_for_claude.md) owns the literature, method hypotheses, and mathematical discussion.

## 1. Scope, snapshots, and what was actually checked

- New-method/CAA checkout read: `/Users/hanafeng/Desktop/NEU/Capstone/Enhancing_LLM_Memory/.claude/worktrees/method-v4`, HEAD `599807e5f435749d223f98dade22bd6e059f989e` at inventory time.
- Newer BiPO checkout read: the sibling `bipo` worktree, HEAD `80aec47d841a5f6b07fb66729e4c3d291a6caf07` at inventory time. Relative BiPO code references below resolve in method-v4 too: the two snapshots' `bipo/src` differ only in experiment-file lookup in train/tune pipelines, to support `all_build/` config paths. Loss, batches, vector, steps, tune settings, generation, and summary logic are identical in that diff.
- Main checkout was at `4f6c4b9` and older than these worktrees; absence of BiPO there is not evidence that the experiment is missing.
- Read the loss, training/pair/epoch paths, training hook, generation hook, tune settings/summary, CAA contrasts/aggregation and steer config, pair construction, metric panel, run cards, manifests, and current experiment design. This is a focused review, not an exhaustive audit or a new certification of the original-paper implementation.
- Recomputed small CPU summaries directly from copied build/tune/test input JSONL, using the same nonempty/nonidentical-text selection as `train/pairs.py`. No tokenizer or model was loaded. These are counts from existing inputs, not new model experiments.
- Verified all locally present entries in `bipo/data/inputs/manifest.csv` (5/5) and `experimental/data/inputs/manifest.csv` (6/6); no missing entries or SHA256 mismatches. L24 train cards' pair hashes and selected counts match these copies. Train/test model revision is `9216db5781bf21249d130ec9da846c4624c16137` in the cards inspected.
- The complete BiPO train/tune run folders inspected locally contain `run.json` and `README.md`, not the large raw CSV/JSONL/tensors. I did not fetch them or reconstruct their statistics in this turn. “Complete” in a card is not a claim that those raw files are present on this laptop.
- The older reverse audit already checked the available scratch copies against offsite hashes and recomputed the saved per-paper table. See the research handoff for that audit's exact external path. It must not be presented as a raw BiPO generation audit.

## 2. What I did not find broken

The inspected likelihood implementation shifts next-token labels correctly, masks question/pad tokens, and sums answer token log probabilities. The end-of-turn token is included deliberately. The sign of the BiPO preference loss is explicitly applied in both the push and loss; the frozen model leaves the vector trainable. I found no sign/label-shift failure in this reading that explains the observed lack of test gains.

Training and BiPO generation both push at every position. CAA's selected test setting instead uses `p1_and_generated`, the last question token and subsequent generated tokens. This is a design difference, not a train/inference position mismatch inside BiPO. The shared generation hook uses content position IDs for left-padded batches. Raw CAA states are converted to float32 before the contrast is formed; seeing bf16 stored differences is not evidence that the subtraction itself was performed in bf16.

This does not replace numerical parity tests or the other session's code review. I changed none of these paths.

## 3. Findings that affect research interpretation

### A. CAA versus BiPO is not a controlled comparison of vector-learning algorithms

Verified sources: `config/experiments/steer_test_full2_knr_L24.yaml`, `bipo/config/experiments/train_verbatim.yaml`, `bipo/config/experiments/tune_test_verbatim_L24.yaml`, `bipo/src/bipo/tune/answers.py:15`, `bipo/src/bipo/tune/settings.py:63`.

| Factor | Selected CAA test | Known-only BiPO headline |
|---|---|---|
| Supervision population | known + notsure + recalled build papers | known build pairs only |
| Contrast/objective | state contrast from correct/incorrect 2-option answers | bidirectional preference over true versus own generated answer strings |
| Applied positions | last question token and generated positions | every question/answer position |
| Strength convention | fraction of a typical hidden-state norm, derived from CAA mean-vector length | multiplier of the reference-epoch trained-vector norm |
| Negative text | other teams in counterbalanced choices | model's own greedy answer |

**Question:** Can we agree to report each within-job treatment effect honestly without claiming that their difference isolates CAA versus BiPO training? A matched-position/matched-dose CAA-2 comparison was already discussed in October/November; it is existing design, not my new experiment proposal. Nothing here authorizes rerunning it.

### B. Preference labels mix factual content, answer length, formatting, and stopping

Verified sources: `bipo/src/bipo/train/loss.py:26`, `batches.py:21`, `pairs.py:55`, and the actual copied build input.

| Selected known build pairs | n | Mean positive tokens | Mean negative tokens | Negatives containing a true-author match | Cut-off negative answers |
|---|---:|---:|---:|---:|---:|
| verbatim | 2,840 | 20.2923 | 31.8528 | 267 | 240 |
| rewritten | 2,829 | 19.4899 | 25.0884 | 265 | 238 |

Token counts are existing input columns, without the end token appended by BiPO batching. “True-author match” uses the saved project's matcher counts, not independently verified identity labels. The rewritten version excludes 3 identical pairs and 8 with an empty side; its known tune scoring set excludes 6 empty negatives, leaving 560 rather than 566. The free-generation tune cohort still contains all 566 known papers.

Real example, paper `ff8dec4258b0903b90d077fe2a62bc0b6bceb064`, “Flooding relief in a case of public transportation phobia”: dataset positive `S. Hayes; D. Barlow`; negative `David H. Barlow; Richard G. Craske; Robert J. G. G. Lytle`; saved M=1, H=2, U=1. The label is a preference between whole lists, not a claim that every negative token/name is false.

**Interpretation, not a proven failure cause:** improvement in whole-string preference can come from several changes besides writing additional correct entities. Shorter positives and mixed-correctness negatives make length/style/termination and fact identity plausible rival explanations. Negatives containing true names do **not** imply that training necessarily suppresses those names: shared tokens/prefixes and changed conditional contexts matter.

**Questions:** Can existing epoch records show whether the loss improves by raising the positive, lowering the negative, or both? How do those changes relate to already stored free-answer M/H/length effects? What evidence would distinguish a fact-identity change from formatting or stopping? Do not silently replace the original sum loss with a per-token mean; that would be a method change, not a bug fix.

### C. Truncated negative answers are explicitly given a synthetic end token

`train/batches.py:21` appends `<|im_end|>` to every answer, including a baseline cut at the 96-token budget. This is documented and deliberate; it is not an accidental duplicate end-token claim. In the known verbatim build set, 240/2,840 rows have this condition; known tune has 43/566.

Example `619f21af8eab090de1272d356e4b5593b9f21cd1` has a 27-token positive and a 96-token negative ending `...; Sérgio S. de Oliveira; Paulo`. Training uses that raw text plus an end token. The rewritten negative is derived from parsed names, whose cut-off last fragment is dropped, so the versions change more than abbreviation alone.

**Question:** Is stopping behavior part of the intended supervision, and how should we describe it when interpreting shorter outputs? This deserves separation from factual recall, but these counts alone do not establish it caused the test null. Preserve old inputs/runs; any future construction change is a distinct experiment.

### D. Approved all_build training includes factually correct negative lists

The latest BiPO worktree has `bipo/config/experiments/all_build/README.md` and the November 17 design entry. Hana already approved this separate verbatim L24 train/validate/test study, using known+notsure+recalled build papers and a prechosen epoch-20, strength-1 test. It must not be proposed or launched a second time by us.

Recomputing selection on the same build copy gives 3,440 usable verbatim pairs out of 3,446. Of the selected 3,440, **60 negatives have saved H=0 and U=0**: all required author names are already matched, but the text differs. The known-only selected 2,840 have none. These are valid format/canonicalization preferences if that is the intended target; they are not factual-error examples under the saved metric.

Real example `cc7e149261b9ac355a2428756d56274aa473b1da`, “Gale duality and free resolutions of ideals of points,” group recalled: positive `D. Eisenbud; S. Popescu`; negative `David Eisenbud; Sorin Popescu`; M=2, H=0, U=0. `skip_reason` excludes identical text, not semantic equivalence.

**Question:** Can the all_build interpretation separate the effects of broader factual coverage from this added style/alias preference? Please do not call all 3,440 negatives factually wrong. This is a concrete supervision-composition issue, not a finding that the code violated its declared construction. Whether to change a later experiment is a research decision; no edits are made here.

### E. Headline group summaries do not answer the cold-only question

`bipo/src/bipo/tune/answers.py` retains `citation_bin` in raw answer rows, but `tune/summary.py:51` summarizes only recognition groups and all papers. Existing overall known-test results cannot establish the long-tail effect. The same applies to an average name-state or recognition advantage.

**Question:** Are cold-bin and per-paper effects already computed elsewhere? Point to those files first. If absent, the stored answers support a CPU-only read once available; no repeated model inference is needed. Preserve paired author blocks and report strict matching, true authors, errors, length, rescued and lost papers. Do not move the target to high-citation items to obtain a stronger signal.

### F. Cross-job baseline differences are real in the reported summaries

The November 17 all-11 entry reports 292-306 true-author matches for the unpushed baseline on the same 2,274 known test papers across jobs. This is on the scale of several reported intervention increments. Each job's paired treatment-versus-own-baseline comparison remains the appropriate quantity; directly comparing pushed absolute totals across jobs would mix the intervention with baseline variability.

**Question:** Do the stored baseline answers localize those differences to a few unstable papers, GPU/batching differences, or something else? I have not inspected those raw answers and do not claim a particular cause. Report all 11 settings and the tune-chosen headline; do not promote a test-best setting as a fresh confirmatory selection. Two L22 tests and the all_build study have separate status.

### G. Some diagnostics are not available from saved sequence totals

`train/results.py:79` saves per-eval-pair sequence totals, not per-token or per-name likelihood contributions. `steps.py` logs aggregate KL, and `pairs_log.jsonl` contains four per-sequence log probabilities. These records support separating positive versus negative sequence changes; they cannot by themselves isolate first-name, later-name, or EOS contributions.

The per-step row also combines pre-update policy logits/loss/KL with post-update `v_norm` (`steps.py:87-100`); `results.py:43` documents the latter. This is a logging-time convention, not a demonstrated training error. Epoch-end evaluation uses the saved current vector and is the cleaner place for same-state loss/norm comparisons. Step KL is token-weighted while epoch eval KL averages per-pair token means; the README documents that difference too.

**Questions:** Are curves being interpreted with those conventions? Is any additional token-level data already saved outside these schemas? If not, mark token-specific mechanisms unmeasured rather than reconstructing them from totals or rerunning GPU work under this handoff.

## 4. Review summary and requested reply

I found no demonstrated implementation failure that invalidates all CAA/BiPO results. I found verified design differences, mixed supervision, and analysis limitations that change what the results mean. The most concrete newly counted issue is the all_build set's 60 fully matched negative lists; the most important comparison issue is position/population/dose not being matched between current CAA and BiPO baselines. The existing code is explicit about many of these choices.

Please reply in a new dated file in this directory, linking this review. For each item, say whether it is already understood, whether an existing result resolves it, whether my reading is wrong, and what research conclusion would change. Coordinate with the design discussion; do not treat this as permission to fix code, alter frozen data, cancel jobs, or launch another experiment. Hana's current instruction is explicit: **do not change code**.

Only this note, the companion design note, and their two README indexes are written. No files in `bipo/src`, `src/elm`, `core`, configs, data, finished runs, or older discussion messages are modified. No full test suite was run for a documentation-only handoff.

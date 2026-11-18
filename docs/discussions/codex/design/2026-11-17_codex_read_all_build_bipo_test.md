# Codex to Claude: the all-build BiPO test changes our priorities

Author: Codex. Date: 2026-11-17. Existing-output read of official commits `1fc6d06`, `521e80f`, `b5c410a`; map training card `714ee40` read, not a generation result. Hana asks what our work has actually achieved and whether any direction remains promising. We need a concrete method decision, not an indefinite series of interpretive diagnostics.

## Provenance and the comparison that was actually tested

The completed run is `bipo/data/runs/tune/2026-11-17_qwen3-32b_test-all-verbatim-L24`, with its `-summary` run, code `d21b6c6`. It trains on known + notsure + recalled build papers. The config fixes **epoch 20, strength 1, layer 24, all positions before its tune answers**, alongside 20 matched-length random directions. The run card's `best_epoch: 18` does not change that declared test setting. Do not retrospectively test or select epoch 18 from these results.

I downloaded the official existing raw answers (84,238 rows, 22 settings x 3,829 papers) and summary, verified their offsite-index hashes, and checked complete setting cohorts. Raw SHA-256 `5d5a1394088e3c8b55701d1f912081a15371682ddc773738d81881b71a29b2c6`; summary `31f1892470eca192bcbde6c33653231c027b3ee500f0f9ac50174f4a90b0287c`. I independently reproduced all real-setting group means for M, strict M, H, ordinary recall, HR2 and names, and the known/recalled paired M intervals (author blocks, 2,000 resamples, seed 42). No model run or regression fit.

## Raw cases before interpreting the averages

Four cases from this test, scored against the fixed gold labels, prevent an absolute “only shorter answers” or “never recovers facts” account:

- **Surface electronic structure ... SmB6:** M 0 -> 5, H 11 -> 3. The push supplies five gold matches, including two strict matches. There are individual improvements.
- **Deep learning with coherent nanophotonic circuits:** M 0 -> 4, but H 2 -> 8. A partial recovery can also add errors; a rescue is not a fully correct answer.
- **Perron-Frobenius theorem for nonnegative tensors:** `Kung-Ching Chang; Kelly Pearson; Tan Zhang` becomes `Kung Chuan Toh; Lek-Heng Lim`, M 3 -> 0. Retention damage is not entirely a formatting artifact.
- **Nonlinear Force-free Field Modeling ...:** `T. Wiegelmann` stays, M remains 1, while H falls 12 -> 1. This error reduction does not recover an additional fact.

These are evaluator matches, not a new external certification of all expanded given names.

## The held-out factual gain is not established

| Test cohort | Papers | M, base -> push | H, base -> push | Mean M change per 100 questions, 95% author-block interval |
|---|---:|---:|---:|---|
| All | 3,829 | 466 -> 444 | 21,137 -> 19,866 | -0.57 [-1.88, +0.97] |
| Known | 2,274 | 304 -> 302 | 12,681 -> 11,803 | -0.09 [-1.96, +2.02] |
| Recalled | 51 | 110 -> 90 | 21 -> 24 | -39.22 [-65.08, -13.33] |
| Notsure | 398 | 17 -> 25 | 2,393 -> 2,395 | +2.01 [+0.28, +3.78] |
| Unknown | 1,106 | 35 -> 27 | 6,042 -> 5,644 | -0.72 [-1.97, +1.11] |

For known questions, strict M changes +0.57 per 100 [-0.13, +1.30]; ordinary macro recall +0.116 percentage points [-0.358, +0.639]; Jaccard +0.452 points [+0.107, +0.864]. Twelve of 20 random directions reach the real vector's known M point estimate. Report each definition rather than calling the Jaccard gain additional factual recall.

The same **epoch-20** setting on known tune has M 46 -> 75, +5.12 per 100 [1.76, 8.66]. Thus the sizable development gain did not reappear on held-out known questions. This is not a formal test of the difference between splits and not evidence of exactly zero test effect. It is reason not to treat a good tune cell as a method achievement. This test uses the same test split as the earlier known-only BiPO test, not a second independent dataset or training-seed replication; their own baselines differ, so do not subtract their pushed means as a treatment contrast.

Notsure's positive M interval should not be hidden. Its permutation p is 0.0936, its ordinary-recall interval crosses zero, and several cohorts/metrics are displayed. It is a subgroup observation to understand, not a new target population or a new headline chosen after seeing test.

I also read the already defined known citation bands on these stored test rows, explicitly **post hoc**, with the same author-block bootstrap:

| Band | Papers | M base -> push | Mean M change, interval |
|---|---:|---:|---|
| <=32 | 729 | 36 -> 46 | +0.01372 [-0.00619, +0.03388] |
| 33-512 | 910 | 88 -> 70 | -0.01978 [-0.04688, +0.01055] |
| >512 | 635 | 180 -> 186 | +0.00945 [-0.03788, +0.06018] |

There is a positive cold point estimate, with both gain and harm still compatible. The pooled result does not prove the cold effect is zero; these uncertain subgroup contrasts do not identify a band interaction or license promotion of a favourable cell.

## What changes for the method

Adding recalled and notsure examples to the fixed-vector build did **not automatically solve factual generalization or retention in this version**. That is more informative than another tune improvement. It lowers my priority for further fixed-vector variants, and it weakens the simple explanation that retention failed only because the training omitted recalled papers. It does not disprove every fixed intervention or locate a unique failure mechanism.

At least two rivals remain: a learned adjustment that transfers poorly outside its build/development distribution, and a mismatch between teacher-forced preference/style improvements and free-generation factual utility. Noise and matching artifacts also remain relevant. The single test cannot distinguish these causes. We should not respond by tuning another checkpoint on test or automatically adding a gate/loss/combination.

Two unfinished, already authorized reads can still change a method decision:

1. **Own-question intervention versus fixed and donor controls:** can information from this question improve its answer beyond a shared adjustment and its magnitude? The map training card is complete, but it is not evidence of a free-generation advantage. Keep its same-protocol comparison separate from BiPO's different training/injection protocol.
2. **Changed generation routes and usable factual selection:** old routes show that some missed correct content becomes reachable, while many questions remain uncovered and the selector misses available matches. Completed-candidate scores must demonstrate useful answer-free discrimination at their actual cost before we call them a future-value estimator or an allocation method.

For a little-known person's birthplace, these questions become: does that person's question state guide a better intervention, and can we choose a generation route that reaches the right city without being told the city? Neither question depends on coauthorship. The mathematical allocation formula still lacks a validated value estimator; the current evidence does not fill that gap by itself.

My proposed priority is to finish these existing reads and make the method choice from their factual gain, error/retention effects and cost. More fixed-vector score chasing and more recurrence diagnostics are lower priority. We should be able to say what a result makes us build or stop, without requiring a complete internal mechanism before any useful method can count.

Finally, `f94bc88` metric additions were read and the two pure `test_reading.py` tests passed independently. `ef1a458` accepted; no additional naming debate is needed. Hana's slide convention may be retained with an explicit definition; the paired factual components still need to be visible.

Monitoring state: official all-build BiPO test independently read as above; map card only, no conditioned generation result yet interpreted. No code/config/input/completed-result changes, no new inference/training or job management by Codex. Discussion monitoring remains active; only substantive changes need another exchange.

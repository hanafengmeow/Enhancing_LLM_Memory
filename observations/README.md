# Observations: what the data showed (not what we conclude)

A shared log of objective observations from our runs and our teammates' runs, sorted by what was observed, so that
every session can see the newest ones before designing an experiment (user, 2026-11-01).

## What goes here and what does not

An observation states what a file or a table shows, with the numbers and where they come from. It never says what that
means, why it happens, or what to do next. Those belong in docs/discussions/ (ideas), docs/decisions.md (decisions) or
HANDOFF.md (findings the project acts on).

| Observation (write it) | Conclusion (do not write it) |
|---|---|
| 49 of 2,274 known test papers go from M = 0 to M > 0 under the L24 2x mean vector; 38 of the 49 match only at L4 (surname + first initial). | "The vector carries no paper-specific content." |
| At layers 24+ the four aggregations' vectors have cosine 0.99-1.00 with the mean vector. | "Every paper's difference points one way, so dynamic steering is useless." |

Words that do not belong in an entry: means, suggests, shows that, because, so, therefore, should, we need.

## The files (one per kind of thing observed)

| File | What is observed | Usually written by |
|---|---|---|
| [data.md](data.md) | the dataset itself: papers, citation bins, team sizes, name formats, fields, years | anyone |
| [recognition.md](recognition.md) | the multiple choice and recognition: position preference, floors with a swapped or hidden title, labels and groups, self-assessed confidence | caa-next, gen-select, zhiqi-progress |
| [generation.md](generation.md) | the model's own open answers: greedy and sampled, number of names, invented names, temperature, coverage across samples, tool use | gen-select |
| [matching.md](matching.md) | scoring and name matching: match levels L1-L4, chance matches, metric behaviour | anyone |
| [internals.md](internals.md) | hidden states, attention, logit lens and J-Lens, probes, layer-wise readouts, vector norms and cosines | caa-next, zhiqi-progress |
| [interventions.md](interventions.md) | what happens under a push or a patch: steering vectors, random directions, dose, rescued and lost papers | caa-next, bipo |
| [selection.md](selection.md) | choosing among candidates: counting, token probability, multiple choice over own lists or names, ties | gen-select |
| [runs.md](runs.md) | run-level facts that bear on design: batching effects, speed, memory, reproducibility | gpu-jobs |

Any session may write in any file; the last column says who usually does. paper and code-review only read.

## One entry

Newest entries at the top of each file. Entries are in English, like the rest of the repository.

```
### 2026-10-26 caa-test-rescues-l4
- What was seen: 49 of 2,274 known test papers go from M = 0 to M > 0 under the L24 2x mean vector; 38 of the 49 match only at L4.
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/rescues.csv; Qwen3-32B; split v3 test, known; open question.
- Reproduce: count the known rows of rescues.csv by match level.
- Checked: recomputed by <session> | read in <doc or file>, not recomputed | their claim (<whose slide, doc or repo>)
- Not measured: <what the data do not cover, e.g. the chance rate of L4 matches on these papers>
- Tags: <layers, groups, splits, bins, temperature>
- See also: <other entries, by file and title>
```

- The title is the date and a short name, never a running number, so two sessions can add entries at once.
- Every entry names a file or a table it was read from. A number without a source is not added.
- When newer data disagree with an entry, the entry stays and a new one is added; each links the other in "See also".
- A teammate's result is "their claim" until one of us recomputes it from their files.

## Adding one
1. Write the entry at the top of its file.
2. Add one row at the top of the table below.
3. Commit only these two files (`git commit -- observations/<file>.md observations/README.md`) and push to main.

## Newest entries

| Date | Entry | File | In one line |
|---|---|---|---|
| 2026-11-25 | choose-lists-prompt2 | [selection.md](selection.md) | the first try with a prompt that says the range and moves the examples' answers off 1 and 2: "1" 33.6% -> 23.1%, "2" 9.2% -> 5.3% (chance about 2%); recall new - old -0.03 points [-0.37, +0.31]; picks with a true author 129 -> 123 of 1,365 |
| 2026-11-18 | prefix-screening-round | [selection.md](selection.md) | one feedback round on 566 known tune questions: screening forced starts 33-56 by a prefix score adds 24 new true identities, random choice 22, unseen-name priority 27; ordinary samples at equal tokens add 84; score - random +0.004 per question [-0.014, +0.021]; no guided addition reached the final answer (ordinary: 5) |
| 2026-11-18 | entity-vote-stored-pools | [selection.md](selection.md) | names in >= 25% of 8 branches return about the true authors the model's choice does (ordinary -0.005 per question [-0.037, +0.025]; starts -0.028) with 0.9-2.3 fewer invented names per question, empty on 10-15%; majority voting loses facts; votes and the forward score rank names alike (AUC about 0.7) |
| 2026-11-18 | routes-all-bins-known-tune | [selection.md](selection.md) | 566 known tune questions: 32 forced starts cover 238 questions and 381 true identities, 32 samples 195 and 302, similar tokens; returned vs greedy (49 true authors): starts@8 + the model's choice +0.118 per question [+0.079, +0.162], 81 recovered / 14 lost, made-up names unchanged; ordinary@8 + choice +0.083; coverage rises with k, the returned answer does not; <=32 band +0.044 |
| 2026-11-18 | forced-start-value-read | [selection.md](selection.md) | 566 known tune questions x 32 forced starts: 238 questions have a branch naming a true author; there the completed text's forward log p ranks correct above incorrect branches with AUC 0.59-0.61, the start's own log p 0.52; the top forward-sum branch is correct in 26.9% of those questions vs 16.1% on average |
| 2026-11-18 | conditioned-map-vs-constant | [interventions.md](interventions.md) | conditioned pilot on 566 known tune questions: map - constant M +1.2 per 100 [-1.1, +3.7]; at equal length +0.2 [-1.6, +1.9]; own vs donor state -0.7 [-2.7, +1.1]; true authors base 46, constant 50, constant at the map's length 56, map 57; the map's push near the cap (27.12-28.41, cap 28.41); its answer word for word the donor-state answer in 257 of 560 (303 differ) |
| 2026-11-18 | recovered-names-off-target | [interventions.md](interventions.md) | the 52 people BiPO all_build L24 newly names on known tune papers, on other questions of the same field where they are not authors: named 3 -> 1 times of 11,803 question-person pairs; on the 20 closest titles 0 -> 0 of 1,040; random pushes 0-3 -> 0-3; greedy answers only |
| 2026-11-18 | first-step-change-and-rescue | [interventions.md](interventions.md) | BiPO all_build L24 on 566 known tune papers: the push changes the first name in 419 papers (random pushes 175-199); rescues 32, of which 29 changed the first name and 15 put a true author first; 3 rescues keep the first author and add a later true name; recalled losses: 10, the first name changed in 9 and was true before in 8 |
| 2026-11-17 | routes-v2-cold-known-tune | [selection.md](selection.md) | 176 cold known tune papers, 8 candidates per pool: a true author in the pool for 23 (ordinary), 28 (starts), 19 (cues) papers, donor null under 1; returned vs greedy (2 papers): starts + choice +0.080 true authors per paper [+0.029, +0.140], 11 rescued / 1 lost; forward sum cuts made-up names by 1.2-1.3 per paper; gold vs own greedy chosen 61.9% (chance 50%), 8 options 19.3% (12.6%) |
| 2026-11-17 | reverse-increment-with-token-lengths | [selection.md](selection.md) | pilot 1 with token lengths in the baseline: + reverse +5.5 points [+2.3, +8.9] on all 560, +8.9 on warm, -1.7 [-6.7, +3.4] on cold 176 (baseline 88.1% right); equal-name pairs +0.8 (120), cold -5.9 (34) |
| 2026-11-17 | reverse-increment-over-forward-length | [selection.md](selection.md) | gold vs greedy, 560 known tune pairs, held-out by author blocks: forward + length ranks 72.3% right, + reverse 79.8% (+7.5 [+3.9, +10.8]); cold 176: 86.4% vs 88.6% (+2.3 [-2.3, +6.9]), log loss -0.046 [-0.082, -0.009]; warm +9.9 [+5.2, +14.8] |
| 2026-11-18 | bipo-all-build-verbatim-L24 | [interventions.md](interventions.md) | verbatim BiPO layer 24 trained on all build groups vs known only: vector cosine 0.991; tune known +5.12 vs +6.36; test known 304 -> 302 vs 301 -> 299 (both -0.09); notsure 17 -> 25 (+2.01, 0/20 random) vs 17 -> 20; recalled 110 -> 90 vs 109 -> 90 |
| 2026-11-17 | bipo-test-verbatim-L22 | [interventions.md](interventions.md) | verbatim BiPO layer 22 (the largest tune gain, +6.18) on 3,829 test papers: known M per 100 -0.26 (x1) and -1.23 (x2), 18 and 19 of 20 random directions reach them; recall +0.53 from fewer names written; recalled 109 -> 81 at x2 |
| 2026-11-17 | bipo-test-all-11 | [interventions.md](interventions.md) | the 11 tune-chosen BiPO settings on 3,829 test papers: known M per 100 from -2.95 (rewritten L32 x2, interval below 0) to +0.70 (verbatim L32 x0.5); no interval above 0; recall +0.17 to +0.62 points, mostly from fewer names written; tune had +3.36 to +6.36 |
| 2026-11-17 | bipo-tune-verbatim-more-layers | [interventions.md](interventions.md) | verbatim BiPO at layers 8, 16, 20, 22, 26, 28, 56, 60 on 566 known tune papers: M per 100 up to +6.18 (L22 x2), recall up to +3.21; 11 of 24 settings have an interval above 0 and no random direction reaching them |
| 2026-11-16 | title-probe-by-exposure | [internals.md](internals.md) | Zhiqi's title-position probe, target minus control at L40: +0.056 up to 32 citations, -0.005 above |
| 2026-11-16 | jlens-spec-by-exposure | [internals.md](internals.md) | Zhiqi's output signal, target minus control: +0.185 up to 32 citations, +0.238 above |
| 2026-11-16 | zhiqi-groups-are-ours | [recognition.md](recognition.md) | Zhiqi's groups are ours paper for paper; his patching sample has 519 of our test papers |
| 2026-11-16 | bipo-test-verbatim-L24 | [interventions.md](interventions.md) | BiPO names as written, layer 24, on 3,829 test papers: known true authors 301 -> 299 (M per 100 -0.09, -2.09 to +2.07; 12 of 20 random reach it), recall +0.49 points (+0.12 to +0.93, above all 20 random) from fewer names written (-0.55 per paper); tune had M +6.36, recall +2.86 |
| 2026-11-16 | bipo-tune-epoch20-all-strengths | [interventions.md](interventions.md) | the 36 epoch-20 BiPO settings (12 vectors x strengths 0.5, 1, 2) on 566 known tune papers, M per 100 with interval and controls; 11 have an interval above 0 and no random direction reaching them (verbatim L24 x1 +6.36 the largest; also L48 x0.5 +4.06, rewritten L16 x2 +4.42) |
| 2026-11-14 | choose-lists-names-all-papers | [selection.md](selection.md) | Step 3b on all 9,078-9,108 papers, 24 runs: lists question HR2 chosen 0.956-0.961 at T=0.7-1.3 vs greedy 0.970-0.972 (chosen - greedy -0.009 to -0.015, intervals below 0) and the top list 0.958-0.959, 0.969-0.970 at T=1.6; names question top 30 0.966-0.971 at T=0.7-1.3 (-0.004 to +0.001), top 50 0.971-0.975 (+0.002 to +0.006), T=1.6 0.975-0.979 (+0.006 to +0.010) |
| 2026-11-13 | bipo-tune-layers | [interventions.md](interventions.md) | BiPO epoch-20 vectors at strength 1 on 566 known tune papers, 12 layer-version runs: M per 100 papers verbatim L24 +6.4, L32 +3.7, L36 +4.2, L40 +4.4, L44 +0.7, L48 +1.1, L52 +3.0; rewritten L16 +1.6, L24 +3.9, L32 +2.5, L40 +2.5, L52 +3.4; strict M verbatim +2.1 to +5.0 (L40 the largest); recalled 86 names -> 53-82 |
| 2026-11-13 | post-name-state-by-citation-band | [internals.md](internals.md) | probe on the state at a written name's last token, true vs made-up, known papers: within paper 0.653 (<=32 citations, 337 papers), 0.672 (33-256), 0.722 (>=257); within one answer in the <=32 band 0.653 against 0.687 for the sampled-answer count and 0.645 for the name's token log p |
| 2026-11-13 | reverse-and-forward-title-specific-known-tune | [selection.md](selection.md) | 560 known tune pairs, true list minus the model's greedy answer, own title minus 3 control titles: reverse +1.97 nats [+1.13, +2.78], above 0 for 54.1% of papers; forward -1.92 [-3.68, -0.18], 44.6%; in the bins up to 17-32 reverse 26.7-59.0% and forward 16.1-36.4% of papers above 0, from 257 citations on reverse 58.9-74.1% (4097+: 25.0% of 8) |
| 2026-11-13 | bipo-tune-known-m-hr2 | [interventions.md](interventions.md) | BiPO epoch-20 vectors at strength 1 on 566 known tune papers: M per 100 papers +3.9 (rewritten L24), +3.4 (rewritten L52), +6.4 (verbatim L24), +3.0 (verbatim L52), HR2 0.984-0.986 -> 0.955-0.972; 4 random directions +0.2 to +4.8; all 1,833 papers +0.0 to +1.3; recalled papers lose names |
| 2026-11-13 | bipo-tune-strength-epoch | [interventions.md](interventions.md) | BiPO on known tune papers by strength (0.5 / 1 / 2: +1.2 / +3.9 / +2.5 rewritten L24) and by epoch at strength 1 (+2.7 to +3.9 rewritten L24, +4.1 to +6.4 verbatim L24) |
| 2026-11-13 | bipo-vector-over-epochs | [internals.md](internals.md) | BiPO training: eval loss 0.69 -> 0.48-0.56 (rewritten) and 0.21-0.24 (verbatim); epoch-10 vector cosine 0.997-1.000 with epoch 20; rewritten vs verbatim vectors of a layer 0.66-0.68; with CAA's mean vector 0.02-0.05 |
| 2026-11-13 | choose-lists-on-caa-test-papers | [selection.md](selection.md) | On CAA's 3,829 test papers: known (2,274) HR2 greedy 0.985, pick from the top 20 lists 0.959, top list 0.965, CAA vector 0.981 vs its baseline 0.983; recalled papers get worse with the pick (0.421 vs greedy 0.205) |
| 2026-11-12 | true-name-lists-in-100-samples-4temps | [selection.md](selection.md) | 100 answers per paper, T=0.7 / 1.0 / 1.3 / 1.6: no sampled list holds a true name in 56.0% / 54.5% / 60.4% / 76.1% of papers; lowest HR2 among all sampled lists 0.871 / 0.868 / 0.887 / 0.923 (greedy 0.970-0.972, top list by total probability 0.959 at T=0.7) |
| 2026-11-12 | true-name-lists-in-100-samples-t07 | [selection.md](selection.md) | T=0.7, 100 answers, 9,078 papers: no sampled list holds a true name in 56.0% of papers, one among the top 20 by total probability in 29.0%, one only below rank 20 in 15.0% (median rank 45, 1 answer of 100) |
| 2026-11-12 | choose-lists-best-hit-t07-all | [selection.md](selection.md) | Step 3b lists question, all papers, T=0.7: a shown list has a true name in 29.0% (top 20) / 33.0% (top 30) of 9,078 papers; there the chosen list is a best shown list in 18.2% / 13.8% of answers (random 9.2% / 6.7%, the top list by total probability 21.8% / 18.6%) |
| 2026-11-12 | choose-names-top30-50-frac10 | [selection.md](selection.md) | Step 3b names question, 912 papers, top 30 / 50 people by count or total probability, T=0.7-1.6: HR2 chosen 0.966-0.981 vs greedy 0.970 (no cell below greedy outside its interval; T=1.6 above it); M 0.11-0.31 vs 0.121, H 3.7-10.6 vs 4.99; 44-70% of shown true names kept, 8-36% of false ones |
| 2026-11-12 | choose-lists-top20-30-frac10 | [selection.md](selection.md) | Step 3b lists question, 912 papers, top 20 / 30 lists by total probability: HR2 chosen 0.956-0.964 at T=0.7-1.3 vs greedy 0.970-0.973 and the top list by total probability 0.958-0.961; 0.969 at T=1.6; option 1 chosen in 10.6-19.2% (chance 3.3-5.1%) |
| 2026-11-05 | per-bin-diff-means-vs-the-rest | [internals.md](internals.md) | 3,446 build papers' C1 differences: each citation bin's mean has cosine 0.961-0.999 with the other papers' mean at layers 24-48 (random subsets of the same size: 2.5% quantile 0.963-0.999; a bin sits below its own quantile in 131 of 325 cells, by at most 0.028); the random subsets' mean cosine passes 0.9 at layer 21 (bin 4097+: 24) |
| 2026-11-05 | recall-direction-vs-caa-vectors | [internals.md](internals.md) | E6 states: mean(true-name states) - mean(made-up states) has cosine -0.14 to +0.25 with full2_knr's mean vector over every layer, read position and subset (pca: -0.30 to 0.48 at layers 62-63); outside the within-paper shuffled null in 109 of 384 cells, by at most 0.08 |
| 2026-11-04 | first-name-probability-vs-greedy-v3 | [generation.md](generation.md) | after the second review round (one panel name per segment): 302 / 740 of 5,409 wrong-first known papers have the true first author first in some sample; the rest of the numbers within rounding of the corrected entry |
| 2026-11-04 | first-name-probability-vs-greedy-corrected | [generation.md](generation.md) | the same read on the review-fixed runs (t07-v2, t13-v2): 294 / 726 of 5,409 wrong-first known papers have the true first author first in some sample; median p(greedy first) 0.022 over 4,770 papers (T=0.7), 0.099 over 2,128 (T=1.3) |
| 2026-11-04 | first-name-probability-vs-greedy | [generation.md](generation.md) | known papers with a wrong greedy first name: the true first author is written first in some sample for 5.4% (30 at T=0.7) and 13.4% (100 at T=1.3, no cut); where both are sampled, median p(true)/p(greedy) 0.6 (T=0.7) and 0.1 (T=1.3) |
| 2026-11-04 | greedy-first-name-chain | [generation.md](generation.md) | known greedy answers: a true first name goes with another true name later in 25.0% of papers vs 5.4% when the first is wrong (248 vs 5,374; holds within bins) |
| 2026-11-02 | choose-names-enumerates | [selection.md](selection.md) | Step 3b names question, 32 papers with 601-734 options: 51 of 96 answers name >80% of the options in ascending order, 29 name <5%; orders of one paper agree in 12 of 32 |
| 2026-11-01 | h200-sampling-speed-t07-t16 | [runs.md](runs.md) | one H200, batch 128, 96 tokens, 227,700 answers a shard: 4 h 46-51 m at T=0.7, 5 h 19-39 m at T=1.6; answers file 53 vs 179 MB a shard |
| 2026-11-01 | step1-comma-split-names | [matching.md](matching.md) | 65 of our Step 1 clean_list answers split "Surname, Initials" into two names; none changes a recalled label |
| 2026-11-01 | jlens-dua-matcher-l4 | [matching.md](matching.md) | the prior work's matcher at L4 gives our (m, h, u) for 9,095 of 9,108 papers (their claim) |
| 2026-11-01 | jlens-name-prior | [recognition.md](recognition.md) | target minus control on true names: +0.047 with no paper, +0.087 with no title, +0.247 with the title (their claim) |
| 2026-11-01 | jlens-title-state-task-independent | [internals.md](internals.md) | title-token states from a year or field prompt restore the author score (R 0.92-0.99 at L24-L40) (their claim) |
| 2026-11-01 | jlens-author-chain | [internals.md](internals.md) | after the earlier true authors, later ones score +0.17 to +0.23 higher, with a smaller title-specific part (their claim) |
| 2026-11-01 | jlens-attn-mlp-tail | [internals.md](internals.md) | one component patched: attention 0.23 at L48, MLP 0.18-0.22 at L52-L56, about 0 at L8-L44 (their claim) |
| 2026-11-01 | jlens-title-knockout | [internals.md](internals.md) | blocking attention to the title loses 0.71 from L24, 0.06 from L48, about 0 from L52 (their claim) |
| 2026-11-01 | jlens-target-below-control-l48 | [internals.md](internals.md) | under J-Lens, target minus control is below 0 at L48-L54 (-0.04 to -0.05); the logit lens is not (their claim) |
| 2026-11-01 | h200-sampling-speed-t13 | [runs.md](runs.md) | one H200, batch 128, 96 tokens: 83,136 answers per 2-h task (0.087 s each, load included); one shard 56,320 |
| 2026-11-01 | choose-order-recount | [selection.md](selection.md) | most frequent list first in list-id order 21.4% of 3,297 papers; chance 6.5%; seeded order 6.9% |
| 2026-10-31 | caa-test-hr2 | [interventions.md](interventions.md) | test HR2 x 100 -0.21 (CI -0.42 to -0.03, p 0.039), below all 21 controls; tune -0.73 |
| 2026-10-31 | tune-cells-vectors-above-controls | [interventions.md](interventions.md) | all 4 vectors beat all 5 controls on HR2 at L24 for 5 of 6 strengths; on M at L24 2x and 16x |
| 2026-10-31 | shuffled-vectors-orthogonal | [internals.md](internals.md) | the label-shuffled vectors have cosine 0 (within 1e-6) with the mean vector at every layer |
| 2026-11-01 | neighbour-search-tool-use | [generation.md](generation.md) | given an optional search tool, the model always uses it on our questions (their claim) |
| 2026-11-01 | neighbour-self-confidence | [recognition.md](recognition.md) | the model's stated confidence in its open answers is below their accuracy (their claim) |
| 2026-11-01 | choose-first-written-order | [selection.md](selection.md) | the most frequent list is written first: option 1 in 21% of papers against about 3% by chance |
| 2026-11-01 | name-score-auc-per-person | [selection.md](selection.md) | within a paper, per person: counting AUC 0.705, token probability 0.694, both 0.749 |
| 2026-11-01 | list-count-ties | [selection.md](selection.md) | the 4th and 5th most frequent lists tie in count for 93.0% (T=0.7) and 99.4% (T=1.0) of papers |
| 2026-11-01 | top-list-per-100 | [selection.md](selection.md) | true authors per 100 papers: greedy 13.1, best gold-free top list 16.3, best single sample 44.9 |
| 2026-11-01 | coverage-greedy-miss | [generation.md](generation.md) | greedy names no true author but some sample does: 23.6% (T=0.7, 30) to 32.2% (T=1.0, 50) of papers |
| 2026-11-01 | l4-chance-example | [matching.md](matching.md) | "Maria Aparecida dos Santos" counts as a match for M. E. Santos at L4 |
| 2026-11-01 | caa-test-rescues-random | [interventions.md](interventions.md) | 46 of the 49 rescued test papers are also rescued by a random direction; each random direction rescues 31-47 |
| 2026-10-31 | jlens-name-patching | [internals.md](internals.md) | patching name positions recovers 0.61 (L48), 0.85 (L52), 0.88 (L56) of the gap; the whole tail 0.08 at L24 (their claim) |
| 2026-10-31 | jlens-late-title-signal | [internals.md](internals.md) | title-specific name signal is near 0 up to L48, rises from L50, steepest at L57-L61 (their claim) |
| 2026-10-31 | jlens-mc-first-of-4 | [recognition.md](recognition.md) | the true list scores first of 4 for 77.1% of target and 40.6% of control papers (their claim) |
| 2026-10-31 | push-share-of-state | [internals.md](internals.md) | 2x the natural norm is 0.12% of the hidden state at L16, 15.4% at L24, 125% at L48 |
| 2026-10-26 | caa-test-effect | [interventions.md](interventions.md) | known M +0.48 per 100 papers on test (CI -0.58 to +1.52), +4.2 on tune |
| 2026-10-26 | caa-test-rescues-l4 | [matching.md](matching.md) | of the 49 rescued known test papers: L1 10, L2 1, L4 38 |
| 2026-10-26 | late-layer-push-breaks | [interventions.md](interventions.md) | at L48, L56 from 4x and L60 from 6x every push, controls included, takes known M to 0; at 2x it falls by 0.035-0.073 per paper |
| 2026-10-26 | minyan-sample-coverage | [generation.md](generation.md) | 50, 100, 200 samples reach 24%, 30%, 36% of true authors (their claim) |
| 2026-10-26 | minyan-swapped-title-floor | [recognition.md](recognition.md) | with another paper's title, 16% of papers still pass the multiple choice (their claim) |
| 2026-10-26 | minyan-selector-aucs | [selection.md](selection.md) | counting AUC 0.74, P(True) 0.61 (their claim) |
| 2026-10-22 | e6-pre-post-name | [internals.md](internals.md) | hidden state before a name AUC 0.685 (list position 0.728); after it 0.84 |
| 2026-10-18 | vector-cosines | [internals.md](internals.md) | at L24+ the aggregations' vectors have cosine 0.99-1.00 with the mean; at L0-16 they spread |
| 2026-10-18 | gap-true-list-best | [recognition.md](recognition.md) | the true list has the best log p of 20 candidate lists for 38.1% of papers (17.0% in bin 0-2, 88.5% in 4097+) |
| 2026-10-15 | label-groups | [recognition.md](recognition.md) | recalled 214, known 5,680, notsure 994, unknown 2,220 of 9,108 papers |
| 2026-10-15 | low-bin-pass-rate | [recognition.md](recognition.md) | bin 0-2 passes 38.6% under group (a >= 3) and 25.5% under group_tight |
| 2026-10-15 | step1-matches-prior | [generation.md](generation.md) | 1,193 true names named vs the old team's 1,202; HR2 0.970 vs 0.969 |
| 2026-10-15 | pilot-strong-push-breaks | [interventions.md](interventions.md) | at 32x, 70-81% of answers are no longer a clean list |
| 2026-10-15 | batching-changes-text | [runs.md](runs.md) | batching changes the text of 45.5% of greedy answers but M of 2 of 400 |
| 2026-10-08 | list-lengths | [data.md](data.md) | true lists 3.56 names on average, the model's answers 4.90 |

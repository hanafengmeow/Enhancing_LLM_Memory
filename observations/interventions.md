# Interventions: what happens under a push or a patch

Steering vectors, random directions, dose, rescued and lost papers. Format and rules: [README.md](README.md).

### 2026-11-18 conditioned-map-vs-constant
- What was seen: the conditioned pilot (a map from the question's state at block 24 to a push at block 32, against a learned constant push, both trained with BiPO's loss on the known build pairs, epoch 10) on the 566 known tune questions, greedy. Paired differences per question with 95% author-block intervals; M per 100 questions:

  | Contrast | M per 100 | H per question | identities recovered / lost |
  |---|---|---|---|
  | map - constant | +1.2 [-1.1, +3.7] | -0.16 [-0.40, +0.07] | 19 / 12 |
  | map - constant_scaled (the constant's direction at the map's length) | +0.2 [-1.6, +1.9] | -0.06 [-0.30, +0.17] | 11 / 10 |
  | constant_scaled - constant | +1.1 [-1.2, +3.5] | -0.10 [-0.34, +0.14] | 16 / 10 |
  | map - map_matched (a donor's push at the question's own length; 560 questions) | -0.7 [-2.7, +1.1] | -0.12 [-0.34, +0.10] | 11 / 15 |
  | map_matched - map_shuffled (560) | +0.4 [-0.4, +1.1] | -0.06 [-0.21, +0.10] | 3 / 1 |
  | map - base | +1.9 [-0.7, +4.6] | -0.18 [-0.42, +0.07] | 26 / 15 |
  | map - map_random | +1.9 [-0.9, +4.8] | -0.23 [-0.49, +0.01] | 26 / 15 |

  True authors named over the 566 questions: base 46, constant 50, constant_scaled 56, map 57, map_shuffled 56 (560), map_matched 58 (560), map_random 46, constant_random 42. Recall M/(M+U) and Jaccard change by under 1 point in every contrast, intervals covering 0; strict M map - constant +0.9 per 100 [0.0, +2.1]. Cold band (181): 1-2 identities recovered or lost in each contrast. Push lengths: constant 14.02; map, its donor settings and constant_scaled median 28.41 (the cap), minimum 27.12. The map's answer is word for word the same as under map_shuffled in 257 of 560 questions, map_matched 273, constant_scaled 179 of 566; M is unchanged between map and map_shuffled in 541 of 560.
  Raw cases read (method-v4): Clifton/Ferreira/Padilla/Skordis (4 of map's 19 recovered identities vs constant) is written identically under map, map_shuffled, map_matched and constant_scaled, while base and constant write "T. P. Sotiriou; V. Faraoni"; Andrychowicz and Zaremba likewise identical in those four; AirSim's Shah and Dey appear under map and constant_scaled but not under the donor settings; Wineland is kept first by constant, constant_scaled and both donor settings and lost by map.
- Data: experimental/data/runs/conditioned/2026-11-18_qwen3-32b_known-rewritten-generate-read (summary.csv, papers.csv, identities.csv; in the cluster clone, on GitHub with the next sync), code f94bc88; generation conditioned/2026-11-18_qwen3-32b_known-rewritten-generate (rows.jsonl.gz); trainings conditioned/2026-11-17_qwen3-32b_known-rewritten-constant and -map.
- Reproduce: experimental/scripts/conditioned/read.py --run conditioned/2026-11-18_qwen3-32b_known-rewritten-generate (Slurm 11966483).
- Checked: summary.csv, papers.csv, identities.csv and rows.jsonl.gz read by method-v4 (2026-11-18); the totals recomputed from papers.csv.
- Not measured: the per-question push vectors (not stored, so no cosine between the map's and the constant's direction); other epochs; the citation bands 33-512 and >512 apart (the read's strata are all, cold, the 176 panel, each without build keys).
- Tags: conditioned push, map, constant, donor state, push length, BiPO loss, known, tune
- See also: 2026-11-18 first-step-change-and-rescue; 2026-11-17 bipo-test-all-11

### 2026-11-18 recovered-names-off-target
- What was seen: for each person a push newly names on a tune question where they are a true author (key "initial. surname", matched under the push, not under the baseline), whether the baseline and the pushed greedy answers name that key on other tune questions where the person is not an author. Two comparison sets fixed from titles before any name was read: every other question of the same field, and the 20 closest titles of that field (Jaccard of title words). Questions where the person is a true co-author are counted apart. Known tune papers, question-identity pairs, named baseline -> push:

  | Push | identities | same field | 20 closest titles | co-author questions |
  |---|---|---|---|---|
  | bipo-ep18-m1 | 52 | 3 -> 1 (of 11,803) | 0 -> 0 (of 1,040) | 0 |
  | random-s1-m1 | 16 | 0 -> 0 (of 3,697) | 0 -> 0 (of 320) | 0 |
  | random-s2-m1 | 19 | 2 -> 2 (of 4,377) | 1 -> 1 (of 380) | 0 |
  | random-s3-m1 | 12 | 2 -> 2 (of 2,561) | 2 -> 2 (of 240) | 0 |
  | random-s4-m1 | 23 | 3 -> 3 (of 5,137) | 3 -> 2 (of 460) | 0 |

  Other groups under bipo-ep18-m1: notsure 3 identities (0 -> 0 of 701; 0 -> 0 of 60; 1 co-author question, 0 -> 0), recalled 2 (0 -> 0 of 472; 0 -> 0 of 40). Raw cases read (method-v4): the 20 closest titles are only loosely topical in a tune set of 1,833 papers. For "Auditory sensitivity in aquatic animals" (A. Popper): two hearing titles, then unrelated psychology; for the superconductor ac-losses paper (T. Coombs): one superconductor title; for the agent-based economics paper (M. Gallegati): none related. Codex (2026-11-17) checked the BiPO transitions independently (0 added, 2 removed, 1 retained).
- Data: experimental/data/runs/first_step/2026-11-18_qwen3-32b_early-commitment-p1-recurrence (recurrence_summary.csv, recurrence.csv; on GitHub since sync 11966002), code a3f5efd; same inputs as first-step-change-and-rescue.
- Reproduce: experimental/scripts/first_step/run.py with config/first_step.yaml (n_near 20; Slurm 11965459).
- Checked: recurrence_summary.csv read by method-v4 on the cluster (2026-11-18); the known rows equal a trial of the same code on copies of the same files.
- Not measured: probability shifts that do not change a greedy answer (only greedy answers are read); the question-identity pairs are correlated, so no interval is given; questions on the recovered people's topics outside tune (build papers have no pushed answers).
- Tags: BiPO, random directions, topic association, recovered identities, off-target names
- See also: 2026-11-18 first-step-change-and-rescue

### 2026-11-18 first-step-change-and-rescue
- What was seen: per paper, a reference answer against an intervened one (BiPO all_build L24 push bipo-ep18-m1 and its four random pushes of the same strength, against the unpushed baseline, every tune paper; routes v2 returned answers against greedy, 176 cold known tune papers), the status (rescued: reference M = 0, new M > 0; lost: the reverse; both0; both_pos) and whether the first name changed (key "initial. surname"). Known tune papers (566), BiPO, papers per status (share with the first name changed; share whose new first name is a true author):

  | Push | rescued | lost | both0 | both_pos |
  |---|---|---|---|---|
  | bipo-ep18-m1 | 32 (0.91; 0.47) | 13 (0.85; 0.00) | 493 (0.75; 0.00) | 28 (0.39; 0.64) |
  | random-s1-m1 | 12 (0.58; 0.25) | 10 (0.50; 0.00) | 513 (0.33; 0.00) | 31 (0.16; 0.61) |
  | random-s2-m1 | 13 (0.69; 0.31) | 8 (0.62; 0.00) | 512 (0.31; 0.00) | 33 (0.12; 0.58) |
  | random-s3-m1 | 7 (0.86; 0.57) | 13 (0.69; 0.00) | 518 (0.31; 0.00) | 28 (0.18; 0.64) |
  | random-s4-m1 | 18 (0.72; 0.28) | 13 (0.62; 0.00) | 507 (0.34; 0.00) | 28 (0.14; 0.61) |

  Recalled tune papers under bipo-ep18-m1: lost 10 (first name changed 0.90; reference first name true 0.80); both_pos 43 (first name changed 0.02). Routes v2 rescues (true author first): ordinary/choice 8 (0.50); ordinary/forward_sum 6 (0.50); starts/choice 11 (0.36); starts/forward_sum 9 (0.44); cues/choice 7 (0.71); cues/forward_sum 10 (0.60); every routes rescue has a first name different from greedy.
  Computed from this run's papers.csv (not in summary.csv): among known papers with baseline M = 0, the first name changed and the paper was rescued in 29 of 397 under bipo-ep18-m1, 7 of 174, 9 of 166, 6 of 168 and 13 of 187 under the four random pushes; with the first name unchanged, 3 of 128 and 5 of 351, 4 of 359, 1 of 357, 5 of 338. These rates condition on a change the push itself made; they are descriptive, not a mediation estimate.
  Raw cases read (method-v4, 2026-11-18): the 3 BiPO rescues with the first name unchanged keep the baseline's first author and add a later true name (e.g. "James F. Drake; Gregory B. Field; James M. Stone" for J. Stone); 3 rescues with a changed first name and the true author not first add one well-known researcher of the topic (Arthur N. Popper, Mauro Gallegati, T. A. Coombs).
- Data: experimental/data/runs/first_step/2026-11-18_qwen3-32b_early-commitment-p1 (summary.csv, papers.csv; in the cluster clone, on GitHub with the next sync), code 1c7e037; inputs experimental/data/inputs/first_step/bipo_all_build_l24_tune.jsonl (from bipo's tune/2026-11-17_qwen3-32b_all-verbatim-L24 answers, sha256 144af6be...), reverse_score/pairs_tune_v3.jsonl, routes/papers_v2.jsonl; upstream routes/2026-11-17_qwen3-32b_cold-known-tune-v2.
- Reproduce: experimental/scripts/first_step/run.py (Slurm 11965134).
- Checked: summary.csv and papers.csv read by method-v4 (2026-11-18); byte-identical to a trial of the same code on copies of the same files.
- Not measured: the first token itself (BiPO stores no token ids); changes within both_pos as recovered and lost identities; uncertainty of the conditional rates; the conditioned pilot and the all-bins routes run.
- Tags: first step, early commitment, BiPO, random directions, routes, rescue, loss, recalled
- See also: interventions.md 2026-11-17 bipo-test-all-11; selection.md 2026-11-17 routes-v2-cold-known-tune

### 2026-11-18 bipo-all-build-verbatim-L24
- What was seen: the verbatim BiPO vector of layer 24 trained on every build group (known + notsure + recalled, 3,446 build papers; bipo/config/experiments/all_build/) against the one trained on known build papers only (2,840; train/2026-11-13_qwen3-32b_verbatim-L24), both 20 epochs.
  Training: epoch-20 vector length 30.02 vs 28.65; cosine between the two epoch-20 vectors 0.991; eval loss 0.195 on 719 tune papers of the 3 groups vs 0.206 on 566 known tune papers; eval pairs preferring the true list 99.7% vs 100%.
  Tune (1,833 papers, epoch 20 x1, all_build vs known-only; true authors named baseline -> pushed, M per 100 papers with 95% author-block interval): known (566) 46 -> 75, +5.12 (+1.76 to +8.66), 0 of 4 random directions reach it, vs 49 -> 85, +6.36 (+2.48 to +10.42); notsure (99) 0 -> 2 vs 0 -> 3; recalled (54) 86 -> 73, -24.07 vs 86 -> 73, -24.07; all 141 -> 158, +0.93 vs 145 -> 169, +1.31. Epoch 18 x1 (the best epoch of the all_build run) known +6.36 (+2.65 to +10.25).
  Test (3,829 papers, epoch 20 x1 fixed before the tune answers, 20 random directions; all_build vs known-only test-verbatim-L24): known (2,274) 304 -> 302, -0.09 (-1.96 to +2.02), 12/20 random reach it, recall +0.45 (+0.11 to +0.86; best random +0.40), names per paper -0.39, vs 301 -> 299, -0.09 (-2.09 to +2.07), 12/20, +0.49, -0.55; notsure (398) 17 -> 25, +2.01 (+0.28 to +3.78), p 0.09, 0/20 (random -0.50 to +1.51), rescued 15, lost 8, vs 17 -> 20, +0.75 (-1.54 to +2.47), 13/20; recalled (51) 110 -> 90, -39.22 (-65.08 to -13.33), vs 109 -> 90, -37.25; unknown (1,106) 35 -> 27 vs 38 -> 28; all 466 -> 444, -0.57 (-1.88 to +0.97), vs 465 -> 437, -0.73 (-2.00 to +0.70).
- Data: bipo/data/runs/train/2026-11-17_qwen3-32b_all-verbatim-L24/epochs.csv and vectors/vector_ep20.pt; tune/2026-11-17_qwen3-32b_all-verbatim-L24-summary/summary.csv; tune/2026-11-17_qwen3-32b_test-all-verbatim-L24-summary/summary.csv; the known-only runs train/2026-11-13_qwen3-32b_verbatim-L24, tune/2026-11-13_qwen3-32b_verbatim-L24-summary, tune/2026-11-16_qwen3-32b_test-verbatim-L24-summary.
- Reproduce: cosine of the two vector_ep20.pt "vector" entries; the summary rows (true authors = round(n x m_base), round(n x m); recall gain = -100 x effect_hr2).
- Checked: read by bipo (2026-11-18) from the files above; cosine computed on the laptop from copies of the two vector files; not compared with the answers files.
- Not measured: an all_build vector at other layers or rewritten names.
- Tags: BiPO, training groups, test, known, notsure, recalled, random directions
- See also: 2026-11-16 bipo-test-verbatim-L24; 2026-11-17 bipo-test-all-11

### 2026-11-17 bipo-test-verbatim-L22
- What was seen: the verbatim BiPO vector of layer 22, epoch 20, at strengths 1 and 2 (the two layer-22 settings that passed the tune rule: M per 100 on the 566 known tune papers +4.42 and +6.18, the largest tune gain), each once on the 3,829 test papers of split v3 against the baseline of its own job and 20 random directions of the same length. Known (2,274 papers): true authors named baseline -> pushed, M per 100 papers with 95% interval over author blocks, random directions reaching it, recall (1 - HR2) gain in points with interval (best random), names written per paper:
  x1: 289 -> 283, -0.26 (-2.27 to +1.99), 18/20, recall +0.53 (+0.12 to +1.00; best random +0.45), names -0.47;
  x2: 312 -> 284, -1.23 (-3.14 to +0.90), 19/20, recall +0.53 (+0.11 to +0.99; best random +0.44), names -0.56.
  All 3,829: x1 452 -> 415, -0.97 (-2.29 to +0.57); x2 472 -> 401, -1.85 (-3.25 to -0.34), 20/20. Recalled (51): x1 110 -> 89 (-41.18, -68.43 to -13.04); x2 109 -> 81 (-54.90, -87.31 to -24.49). Unknown (1,106): x1 36 -> 24; x2 35 -> 17 (-1.63, -2.67 to -0.35). Notsure (398): x1 17 -> 19; x2 16 -> 19.
- Data: bipo/data/runs/tune/2026-11-17_qwen3-32b_test-verbatim-L22[-m2]-summary/summary.csv (cluster clone, on GitHub after sync 11958846), setting bipo-ep20-m1 / bipo-ep20-m2 and random-s1..20, groups known, all, recalled, unknown, notsure.
- Reproduce: the summary rows; true authors named = round(n x m_base) and round(n x m); recall gain = -100 x effect_hr2.
- Checked: read by bipo (2026-11-17) from the two summaries; not compared with the answers files.
- Not measured: the other 9 verbatim settings that passed the tune rule (L8 x1, L16 x0.5/x1/x2, L20 x0.5/x1, L26 x1, L28 x0.5/x1) on test.
- Tags: BiPO, test, known, recall, M, random directions
- See also: 2026-11-17 bipo-test-all-11; 2026-11-17 bipo-tune-verbatim-more-layers

### 2026-11-17 bipo-test-all-11
- What was seen: the 11 BiPO settings chosen on tune (epoch 20; on the 566 known tune papers an M interval above 0 and no random direction of the strength reaching it), each once on the 3,829 test papers of split v3 against the baseline of its own job and 20 random directions of the same length. Known (2,274 papers), true authors named baseline -> pushed, M per 100 papers with 95% interval over author blocks, random directions reaching it, recall (1 - HR2) gain in points (best random), names written per paper; tune M per 100 in brackets:
  verbatim L24 x1: 301 -> 299, -0.09 (-2.09 to +2.07), 12/20, recall +0.49 (+0.40), names -0.55 [tune +6.36];
  verbatim L36 x1: 297 -> 306, +0.40 (-1.91 to +2.66), 8/20, +0.62 (+0.53), -0.59 [+4.24];
  verbatim L32 x0.5: 292 -> 308, +0.70 (-1.20 to +2.82), 1/20, +0.58 (+0.23), -0.48 [+3.89];
  verbatim L32 x1: 306 -> 271, -1.54 (-3.67 to +0.81), 20/20, +0.48 (+0.36), -0.50 [+3.71];
  verbatim L40 x1: 301 -> 309, +0.35 (-2.50 to +3.40), 3/20, +0.59 (+0.56), +0.32 [+4.42];
  verbatim L48 x0.5: 300 -> 315, +0.66 (-1.76 to +2.90), 3/20, +0.28 (+0.29), +0.03 [+4.06];
  rewritten L24 x1: 297 -> 304, +0.31 (-1.28 to +2.04), 8/20, +0.56 (+0.34), -0.59 [+3.89];
  rewritten L16 x2: 295 -> 300, +0.22 (-1.69 to +2.21), 17/20, +0.61 (+0.47), -0.38 [+4.42];
  rewritten L32 x2: 301 -> 234, -2.95 (-5.02 to -0.67), 20/20, +0.37 (+0.52), -1.23 [+3.36];
  rewritten L40 x0.5: 301 -> 296, -0.22 (-1.69 to +1.31), 11/20, +0.43 (+0.20), -0.05 [+3.71];
  rewritten L52 x1: 293 -> 277, -0.70 (-2.39 to +0.93), 19/20, +0.17 (+0.32), -0.77 [+3.36].
  No interval lies above 0; two lie below 0 (rewritten L32 x2 on known; verbatim L32 x1 and rewritten L32 x2 on all 3,829: -1.62, -3.10 to -0.08; -3.16, -4.57 to -1.36). Recalled papers (51): 109 -> 77 to 108 true authors under the 11 settings.
- Data: bipo/data/runs/tune/2026-11-16_qwen3-32b_test-<version>-L<layer>[-m05|-m2]-summary/summary.csv (cluster clone), setting bipo-ep20-m<strength> and random-s1..20-m<strength>, groups known, all, recalled.
- Reproduce: the summary rows; true authors named = round(n x m_base) and round(n x m); recall gain = -100 x effect_hr2.
- Checked: read by bipo (2026-11-17) from the 11 summaries; not compared with the answers files.
- Not measured: verbatim L22 x1 and x2 on test (queued 2026-11-17).
- Tags: BiPO, test, known, recall, M, random directions
- See also: 2026-11-16 bipo-test-verbatim-L24; 2026-11-16 bipo-tune-epoch20-all-strengths; 2026-11-17 bipo-tune-verbatim-more-layers

### 2026-11-17 bipo-tune-verbatim-more-layers
- What was seen: the verbatim BiPO vectors trained on 2026-11-14 at layers 8, 16, 20, 22, 26, 28, 56, 60, epoch 20, on the 566 known tune papers against 4 random directions per strength; M per 100 papers (95% interval), recall gain in points:
  L8: x0.5 +0.71 (-1.60 to +3.20), x1 +4.95 (+1.59 to +8.32), x2 +3.00 (-0.18 to +6.36); recall +0.59, +1.84, +1.82.
  L16: x0.5 +2.65 (+0.35 to +5.12), x1 +5.12 (+1.76 to +8.79), x2 +5.65 (+1.77 to +9.93); recall +0.87, +2.53, +2.67.
  L20: x0.5 +3.00 (+0.18 to +6.00), x1 +4.06 (+0.53 to +7.76), x2 +3.36 (-0.35 to +7.57); recall +1.01, +2.23, +2.14.
  L22: x0.5 +1.77 (-0.88 to +4.59), x1 +4.42 (+1.06 to +7.77), x2 +6.18 (+2.12 to +10.58); recall +0.85, +2.23, +3.21.
  L26: x0.5 +1.77 (-0.53 to +4.23), x1 +4.06 (+1.23 to +7.21), x2 +2.47 (-0.71 to +5.83); recall +0.71, +2.31, +2.20.
  L28: x0.5 +2.65 (+0.18 to +5.13), x1 +3.89 (+0.88 to +7.26), x2 +2.47 (-0.88 to +6.18); recall +1.03, +2.51, +2.17.
  L56: x0.5 +0.00 (-2.13 to +2.30), x1 +1.77 (-0.71 to +4.41), x2 +2.12 (-0.88 to +5.31); recall +0.45, +1.03, +1.41.
  L60: x0.5 +1.24 (-1.42 to +3.89), x1 +2.47 (-0.18 to +5.13), x2 +0.88 (-1.94 to +3.89); recall +0.81, +1.17, +1.45.
  Best random direction per strength, M per 100: 0.71 to 4.59. Eleven of these 24 settings have an interval above 0 and no random direction reaching them: L8 x1, L16 x0.5, x1, x2, L20 x0.5, x1, L22 x1, x2, L26 x1, L28 x0.5, x1.
- Data: bipo/data/runs/tune/2026-11-16_qwen3-32b_verbatim-L{8,16,22,26,28,56,60}-summary and 2026-11-17_qwen3-32b_verbatim-L20-summary, summary.csv (cluster clone), group known.
- Reproduce: rows kind bipo, epoch 20; random rows of the same multiplier.
- Checked: read by bipo (2026-11-17) from the summaries.
- Tags: BiPO, tune, layers, known, recall, M, random directions
- See also: 2026-11-16 bipo-tune-epoch20-all-strengths; 2026-11-17 bipo-test-all-11

### 2026-11-16 bipo-test-verbatim-L24
- What was seen: the BiPO vector, names as written, layer 24, epoch 20, strength 1, on the 3,829 test papers of split v3 (the tune-chosen headline setting), against the unpushed baseline of the same job and 20 random directions of the same length. Known (2,274): true authors named 301 -> 299, M per 100 papers -0.09 (95% interval over author blocks -2.09 to +2.07, p 0.97), 12 of 20 random directions reach it (random -0.57 to +1.10); strict M per 100 +0.26 (-0.44 to +1.10); recall (1 - HR2) +0.49 points (+0.12 to +0.93), above all 20 random directions (+0.09 to +0.40); names written per paper -0.55 (-0.77 to -0.35; random -0.21 to +0.12), made-up names per paper -0.54 (random -0.22 to +0.11); papers newly naming a true author 82, no longer naming any 112. All 3,829: M per 100 -0.73 (-2.00 to +0.70), recall +0.22 (-0.02 to +0.54). Recalled (51): 109 -> 90 true authors (M per 100 -37.3, -62.0 to -12.5; random -25.5 to -2.0). On tune the same setting gave M per 100 +6.36 and recall +2.86 on the 566 known tune papers.
- Data: bipo/data/runs/tune/2026-11-16_qwen3-32b_test-verbatim-L24-summary/summary.csv (cluster clone; answers run tune/2026-11-16_qwen3-32b_test-verbatim-L24), setting bipo-ep20-m1 and random-s1..20-m1, groups known, all, recalled.
- Reproduce: the summary rows; recall gain = -100 x effect_hr2.
- Checked: read by bipo (2026-11-16) from the summary written on the cluster; not yet compared with the answers file.
- Not measured: the other 10 test settings (running); the rewritten layer-24 vector on test (running).
- Tags: BiPO, test, known, recall, M, random directions
- See also: interventions.md 2026-11-16 bipo-tune-epoch20-all-strengths; 2026-11-13 bipo-tune-layers

### 2026-11-16 bipo-tune-epoch20-all-strengths
- What was seen: the 36 epoch-20 settings of the 12 BiPO tune runs (12 vectors x strengths 0.5, 1, 2), on the 566 known tune papers of split v3: M per 100 papers against the unpushed baseline of the same run, with the 95% author-block interval and the number of the 4 random directions of the same strength that reach it, written "effect (low to high; controls)"; a star marks the 11 settings whose interval is above 0 and that no random direction reaches. verbatim-L24: x0.5 +1.06 (-1.59 to +3.85; 1), x1 +6.36 (+2.48 to +10.42; 0)*, x2 +1.94 (-1.42 to +5.82; 1); verbatim-L32: x0.5 +3.89 (+0.71 to +7.08; 0)*, x1 +3.71 (+0.18 to +7.39; 0)*, x2 +2.47 (-1.24 to +6.37; 1); verbatim-L36: x0.5 +2.83 (+0.00 to +5.82; 0), x1 +4.24 (+0.88 to +7.94; 0)*, x2 -1.41 (-4.59 to +1.77; 4); verbatim-L40: x0.5 +2.47 (-0.35 to +5.48; 0), x1 +4.42 (+0.71 to +8.48; 0)*, x2 -2.47 (-5.68 to +0.88; 4); verbatim-L44: x0.5 +2.65 (-0.35 to +6.00; 0), x1 +0.71 (-2.65 to +4.07; 4), x2 -5.65 (-8.50 to -2.84; 4); verbatim-L48: x0.5 +4.06 (+0.71 to +7.76; 0)*, x1 +1.06 (-2.12 to +4.59; 3), x2 -7.24 (-9.58 to -4.96; 4); verbatim-L52: x0.5 +2.65 (+0.00 to +5.32; 1), x1 +3.00 (+0.17 to +6.18; 1), x2 +0.00 (-2.65 to +2.65; 4); rewritten-L16: x0.5 +0.18 (-1.59 to +2.12; 4), x1 +1.59 (-1.06 to +4.42; 2), x2 +4.42 (+1.23 to +7.94; 0)*; rewritten-L24: x0.5 +1.24 (-1.06 to +3.71; 2), x1 +3.89 (+1.06 to +6.73; 0)*, x2 +2.47 (-0.35 to +5.66; 0); rewritten-L32: x0.5 +2.65 (+0.00 to +5.45; 0), x1 +2.47 (-0.18 to +5.29; 1), x2 +3.36 (+0.18 to +6.53; 0)*; rewritten-L40: x0.5 +3.71 (+0.88 to +6.56; 0)*, x1 +2.47 (-0.18 to +5.12; 3), x2 +1.59 (-1.24 to +4.43; 4); rewritten-L52: x0.5 +1.06 (-1.24 to +3.52; 1), x1 +3.36 (+0.71 to +6.19; 0)*, x2 +2.83 (-0.35 to +6.02; 1).
- Data: bipo/data/runs/tune/2026-11-13_qwen3-32b_{rewritten-L16, -L24, -L32, -L40, -L52, verbatim-L24, -L32, -L36, -L40, -L44, -L48, -L52}-summary/summary.csv, rows kind bipo, epoch 20, group known (columns effect_m, ci_low_m, ci_high_m, controls_above). The summary files are in the cluster clone and, since 2026-11-16, in the Hugging Face backup (backup job 11914456; bipo/data/offsite.csv, 3 rows per summary run), not in git; the answers runs they are computed from are in the backup too.
- Reproduce: read those rows; x100; star = ci_low_m > 0 and controls_above = 0.
- Checked: read by bipo (2026-11-14) from the 12 summary files; code-review recomputed the star rule over the 36 settings and got the same 11 (2026-11-16). The strength-1 column equals the entry bipo-tune-layers.
- Not measured: the test part (the 11 starred settings are the ones sent to it: bipo/docs/designdoc.md, the test part); epochs other than 20 are in the same files and not listed here.
- Tags: BiPO, tune, known, epoch 20, strength, random directions, test settings
- See also: interventions.md 2026-11-13 bipo-tune-layers

### 2026-11-13 bipo-tune-layers
- What was seen: 12 BiPO vectors (each trained 20 epochs on the known build pairs; rewritten pairs at layers 16, 24, 32, 40, 52; verbatim pairs at layers 24, 32, 36, 40, 44, 48, 52), the epoch-20 vector added at every position at its trained length (strength 1), on the 566 known tune papers, pushed against unpushed in the same job. M change per 100 papers (95% interval; how many of the run's 4 random directions of the same length reach it): rewritten L16 +1.59 (-1.06 to +4.42; 2), L24 +3.89 (+1.06 to +6.73; 0), L32 +2.47 (-0.18 to +5.29; 1), L40 +2.47 (-0.18 to +5.12; 3), L52 +3.36 (+0.71 to +6.19; 0); verbatim L24 +6.36 (+2.48 to +10.42; 0), L32 +3.71 (+0.18 to +7.39; 0), L36 +4.24 (+0.88 to +7.94; 0), L40 +4.42 (+0.71 to +8.48; 0), L44 +0.71 (-2.65 to +4.07; 4), L48 +1.06 (-2.12 to +4.59; 3), L52 +3.00 (+0.17 to +6.18; 1). Strict M (matches at L1-L3 only) change per 100 papers: rewritten +0.71, +0.71, +0.88, +0.88, +0.88 (every interval reaches 0); verbatim L24 +2.83 (+1.06 to +4.60), L32 +2.12 (+0.35 to +3.89), L36 +2.83 (+1.06 to +4.76), L40 +4.95 (+2.48 to +7.61), L44 +3.71 (+1.77 to +5.83), L48 +3.36 (+1.42 to +5.64), L52 +1.06 (0.00 to +2.30); the 48 random directions' strict M changes: -0.35 to +1.41. HR2 change on known papers: rewritten -0.006, -0.016, -0.016, -0.017, -0.012; verbatim -0.029, -0.023, -0.027, -0.025, -0.015, -0.009, -0.018 (random directions -0.001 to -0.011). Rescued / lost known papers, verbatim: 33 / 14, 27 / 17, 29 / 19, 26 / 21, 22 / 26, 20 / 25, 23 / 14; of the rescued, at L1: 11, 9, 9, 13, 12, 12, 7. The 54 recalled tune papers, 86 names unpushed, pushed: rewritten 79, 77, 79, 65, 82; verbatim 73, 73, 69, 64, 59, 53, 67; under the runs' random directions 73-86 at layers 16-36, 76-85 at layer 40, 76-77 at layer 44, 65-81 at layer 48, 68-86 at layer 52. Other strengths, verbatim L24 to L52, known M per 100 papers: strength 0.5 +1.06, +3.89, +2.83, +2.47, +2.65, +4.06, +2.65; strength 2 +1.94, +2.47, -1.41, -2.47, -5.65, -7.24, 0.00; recalled names at strength 2: 65, 56, 51, 45, 20, 12, 56. Held-out training loss at epoch 20 (560 known tune pairs): rewritten 0.518, 0.499, 0.478, 0.408, 0.556; verbatim 0.206, 0.195, 0.168, 0.117, 0.100, 0.111, 0.242. The 99 notsure papers: 0 names unpushed, 0-3 pushed in every run.
- Data: bipo/data/runs/tune/2026-11-13_qwen3-32b_{rewritten-L16, -L24, -L32, -L40, -L52, verbatim-L24, -L32, -L36, -L40, -L44, -L48, -L52}-summary/summary.csv (the cluster clone and the Hugging Face backup; the summary files were backed up on 2026-11-16, backup job 11914456, until then only the answers runs were: bipo/data/offsite.csv; settings bipo-ep20-m0.5, -m1, -m2 and random-s1..4; groups known, recalled, notsure); bipo/data/runs/train/2026-11-13_qwen3-32b_<version>-L<layer>/epochs.csv (rewritten layer 24: rewritten-wb-L24); Qwen3-32B; split v3 tune; open question, greedy, batch 128.
- Reproduce: the summary.csv rows of those settings and groups; M totals = m_base x n and m x n.
- Checked: read by bipo (2026-11-13) from the 12 summary runs written by bipo/scripts/tune/summarize.py on the cluster; the four runs of the entry bipo-tune-known-m-hr2 are equal to it cell for cell (the verbatim-L52 summary included).
- Not measured: the test part; more than 4 random directions per strength; the rewritten version at layers 36, 44, 48; a label-shuffled BiPO vector. 93 BiPO settings (12 runs, 2 or 3 epochs each, 3 strengths) were run on these papers.
- Tags: BiPO, tune, known, recalled, layers 16-52, strict M, strength, HR2
- See also: interventions.md 2026-11-13 bipo-tune-known-m-hr2; interventions.md 2026-10-26 late-layer-push-breaks

### 2026-11-13 bipo-tune-known-m-hr2
- What was seen: four BiPO vectors (trained 20 epochs on the known build pairs; layer 24 or 52; pairs verbatim or both sides rewritten to "initial. surname"), the epoch-20 vector added at every position at its trained length, on the 566 known tune papers, pushed against unpushed in the same job: rewritten L24 M 45 -> 67 names (+3.89 per 100 papers, 95% interval +1.06 to +6.73, p 0.010), HR2 0.985 -> 0.969; rewritten L52 46 -> 65 (+3.36, +0.71 to +6.20, p 0.027), HR2 0.984 -> 0.972; verbatim L24 49 -> 85 (+6.36, +2.48 to +10.42, p 0.002), HR2 0.984 -> 0.955, strict M 5 -> 21; verbatim L52 43 -> 60 (+3.00, +0.17 to +6.18, p 0.080), HR2 0.986 -> 0.968. The 4 random directions of the same length per run: +0.5 to +1.1, +0.2 to +2.8, -0.7 to +1.6, +1.2 to +4.8 per 100 papers (one above the verbatim L52 vector, none above the other three); their HR2 changes -0.001 to -0.011. H per paper falls under every vector (4.40 -> 3.93, 4.46 -> 3.87, 4.47 -> 3.95, 4.49 -> 3.69). Rescued / lost known papers: 24 / 12, 18 / 9, 33 / 14, 23 / 14 (random directions of the first three runs 8-19 / 7-14); of the rescued 20, 16, 22 match at L4 only in the first three runs. On all 1,833 tune papers M changes by +0.49, +0.93, +1.31, 0.00 per 100 papers, every interval reaching 0; the 54 recalled papers go from 86 names to 77, 82, 73, 67.
- Data: bipo/data/runs/tune/2026-11-13_qwen3-32b_{rewritten-L24, rewritten-L52, verbatim-L24, verbatim-L52}/answers.jsonl and their -summary/summary.csv (the cluster clone and the Hugging Face backup; setting bipo-ep20-m1, groups known, all, recalled); train runs bipo/data/runs/train/2026-11-13_qwen3-32b_{rewritten-wb-L24, rewritten-L52, verbatim-L24, verbatim-L52}; Qwen3-32B; split v3 tune; open question, greedy, batch 128.
- Reproduce: bipo/scripts/tune/summarize.py --run tune/<the answers run>; the M totals and HR2 means from answers.jsonl by setting and group.
- Checked: recomputed by bipo (2026-11-13) from the answers files with the step's summary code; equal cell for cell to the three summary runs of jobs 11851071-73; the verbatim-L52 summary run (job 11851595) not read yet.
- Not measured: the test part; a label-shuffled BiPO vector; more than 4 random directions per strength; vectors trained on every build paper.
- Tags: BiPO, tune, known, recalled, L24, L52, strength 1, HR2, M
- See also: interventions.md 2026-10-31 caa-test-hr2; interventions.md 2026-11-13 bipo-tune-strength-epoch; internals.md 2026-11-13 bipo-vector-over-epochs

### 2026-11-13 bipo-tune-strength-epoch
- What was seen: on the 566 known tune papers, M per 100 papers against unpushed. By strength (epoch-20 vector, the push = strength x that vector's length): rewritten L24 +1.24 at 0.5 (interval -1.06 to +3.71), +3.89 at 1, +2.47 at 2 (-0.35 to +5.66); verbatim L24 +1.06 at 0.5 (-1.59 to +3.85), +6.36 at 1, +1.94 at 2 (-1.42 to +5.82). By epoch at strength 1 (each epoch's direction at the epoch-20 length): rewritten L24 +3.00 (epoch 10), +2.65 (epoch 19, lowest eval loss), +3.89 (epoch 20); verbatim L24 +5.48 (10), +4.06 (18, lowest eval loss), +6.36 (20); rewritten L52 +3.36 (10) and +3.36 (20). At strength 2 the 54 recalled papers lose 31 to 41 names per 100 papers under every vector of the first three runs (verbatim L52 not read).
- Data: as bipo-tune-known-m-hr2 (summary.csv, settings bipo-ep<k>-m<x>).
- Reproduce: the known rows of summary.csv.
- Checked: recomputed by bipo (2026-11-13).
- Not measured: strengths between 1 and 2; epochs before 10.
- Tags: BiPO, tune, known, dose, epochs
- See also: interventions.md 2026-11-13 bipo-tune-known-m-hr2

### 2026-10-31 tune-cells-vectors-above-controls
- What was seen: on 566 known tune papers, over 16 layers x 6 strengths, the cells where all 4 vectors (mean, median, wmean, pca of known + notsure + recalled) beat all 5 of the cell's controls: on HR2 (lower than the lowest control) L24 at 2x, 4x, 6x, 8x, 16x, L48 and L60 at 2x, L40 at 16x; on M (higher than the highest control) L24 at 2x and 16x, L48 and L60 at 2x, L20 and L28 at 8x. At L48 and L60, 2x, every vector and control lowers M (about -6 per 100 papers).
- Data: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16/e5_settings.csv and e5_controls.csv (both tune runs, each against its own baseline).
- Reproduce: per cell, the 4 real +v settings' effect against control_min / control_max of e5_controls.csv; figure F7 of ELM_TrainningData/paper_figures_2026-10-31/make_figures.py.
- Checked: recomputed by results (2026-10-31).
- Not measured: the other 48 layers (not in this look); cells pooled over neighbouring layers.
- Tags: tune, known, layers 0-60, strengths 1x-16x, HR2, M
- See also: interventions.md 2026-10-26 late-layer-push-breaks

### 2026-10-31 caa-test-hr2
- What was seen: on 2,274 known test papers the setting real-c1-mean-L24-a0.1544-p1gen-plus changes HR2 by -0.21 x 100 (95% CI -0.42 to -0.03, p 0.039, paired bootstrap over 1,520 author blocks; one setting, no correction); against each of its 21 controls the difference is -0.31 to -0.04 x 100 (21 of 21 below 0). On 566 known tune papers: -0.73 x 100 (95% CI -1.42 to -0.23, bootstrap over papers). Papers whose HR2 goes down: 91 (controls 71-93); up: 77 (controls 70-98). Papers that newly name a true author: 49 (controls 31-47); that no longer name any: 36 (controls 34-51).
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/tests.csv (metric hr2, columns statistic, p, ci_low, ci_high only) and papers.csv (m, d_m, d_hr2); tune: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16/e5_settings.csv.
- Reproduce: tests.csv rows group known, variant all, metric hr2; papers.csv known rows per setting: baseline M = m - d_m, counts of d_hr2 < 0 and > 0. Figures F4, F11 of ELM_TrainningData/paper_figures_2026-10-31/make_figures.py.
- Checked: recomputed by results (2026-10-31); tests.csv's hr2 rank and share columns not read (reversed, AC-1).
- Not measured: HR2 change per citation bin as a paired difference (bin_intervals.csv holds each setting's own interval only).
- Tags: L24, test, tune, HR2, known
- See also: interventions.md 2026-10-26 caa-test-effect; interventions.md 2026-11-01 caa-test-rescues-random

### 2026-11-01 caa-test-rescues-random
- What was seen: of the 49 known test papers rescued (M 0 -> M > 0) by the chosen setting, 46 are also rescued by at least one of the 20 random directions and 42 by at least 3 of them; each random direction alone rescues 31-47 papers.
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/papers.csv; split v3 test, 2,274 known papers.
- Reproduce: per known paper with baseline M = 0, the settings under which M > 0.
- Checked: recomputed by caa-next (2026-11-01).
- Not measured: -
- Tags: L24, test, random directions
- See also: matching.md 2026-10-26 caa-test-rescues-l4

### 2026-10-26 caa-test-effect
- What was seen: on 2,274 known test papers the setting real-c1-mean-L24-a0.1544-p1gen-plus changes M by +0.48 per 100 papers (95% CI -0.58 to +1.52, p 0.44, paired bootstrap over 1,520 author blocks); on 566 known tune papers the same setting gave +4.2 per 100.
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/tests.csv; tune: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16.
- Reproduce: tests.csv, metric m, group known.
- Checked: read in docs/experiment_design.md (change line 2026-10-27), not recomputed.
- Not measured: -
- Tags: L24, test, tune
- See also: interventions.md 2026-11-01 caa-test-rescues-random

### 2026-10-26 late-layer-push-breaks
- What was seen: at L48 and L56 from 4x the natural norm, and at L60 from 6x, every push (vectors and controls alike) takes known M to 0 (change -0.074 to -0.078 per paper; baseline 0.078 on the A100 run, 0.076 on the H200 run) and recalled papers lose all their names (baseline 1.69 and 1.63). At 2x, known M falls by 0.064-0.073 per paper at L48 and L56 and by 0.035-0.059 at L60; recalled papers lose 1.24-1.52 names each. At 1x at L60 the 4 vectors change known M by +0.002 to +0.023 per paper and the 5 controls by at most +0.004.
- Data: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16, e5.csv and e5_controls.csv; 566 known and 54 recalled tune papers.
- Reproduce: e5.csv rows of those layers, strengths 2-16.
- Checked: recomputed by caa-next (2026-10-30).
- Not measured: pushes below 46% of the hidden state at these layers.
- Tags: late layers, dose, recalled
- See also: internals.md 2026-10-31 push-share-of-state

### 2026-10-15 pilot-strong-push-breaks
- What was seen: in the strength sweep (mean and pca vectors, L24 and L32, 4-32x the natural norm), the share of answers identical to the no-push answer falls from 30-39% at 4x to 0% at 32x; at 32x, 70-81% of answers are no longer a clean list (12-16 names, mostly made up); no setting raised M on the 40 known papers above the no-push 0.10.
- Data: data/runs/steer/2026-10-15_qwen3-32b_v3_pilot_strength_c_low; 70 tune papers of split v2-pilot.
- Reproduce: the run's summaries.
- Checked: read in docs/discussions/analysis/README.md E3, not recomputed.
- Not measured: -
- Tags: pilot, dose
- See also: interventions.md 2026-10-26 late-layer-push-breaks

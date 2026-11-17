# Internals: hidden states, attention, lenses, probes, vectors

Hidden states, attention, logit lens and J-Lens, probes, layer-wise readouts, vector norms and cosines. Format and
rules: [README.md](README.md).

### 2026-11-16 jlens-spec-by-exposure
- What was seen: Zhiqi's Stage 10 title-specific output signal at name positions, target minus control within citation bin (bins with at least 30 papers per group, weights n_t*n_c/(n_t+n_c)):
  - Bins up to 32 citations: +0.185, per bin 0.175 (9-16) to 0.191 (3-4).
  - Bins above 32: +0.238; difference -0.053 [-0.077, -0.028], an approximate interval built from per-bin intervals.
  - Logit lens L62: +0.197 vs +0.273.
  - Public J-Lens L48: -0.020 vs -0.077.
  - Logit lens L24-L56: about equal in the two halves.
- Data: Zhiqi's repo (github.com/ZhiQ1/jlens-authorship-recall) at f933662, experiment_files/351_stage10/summary_title/A_group_bin_layer.csv (column spec_mean_nlr_mean by group_tight, citation_bin, readout, layer). Qwen3-32B; plain completion prompt, teacher-forced authors; all 9,108 papers; target = our known with a = 4 and p_true >= 0.5 (4,621), control = our unknown (2,220).
- Reproduce: per bin, mean(target) - mean(control) of spec_mean_nlr_mean; weighted mean over the bins on each side.
- Checked: recomputed by zhiqi-progress (2026-11-16): the output row twice, independently; the lens rows once.
- Not measured: per-paper intervals (the per-paper file is not in his repo); patching recovery by bin (no per-paper or per-bin patching file there).
- Tags: J-Lens, exposure, citation bin, target, control
- See also: internals.md 2026-10-31 jlens-late-title-signal; internals.md 2026-11-16 title-probe-by-exposure

### 2026-11-16 title-probe-by-exposure
- What was seen: Zhiqi's title-position probe reads the model's own late state from the last title token's state at L40, a ridge fit on true-title rows only and 5-fold by author team. Its title-specific score, target minus control within citation bin:

  | Run | Bins up to 32 citations | Bins above 32 |
  |---|---|---|
  | first surname token | +0.056 [+0.033, +0.078] | -0.005 [-0.032, +0.021] |
  | first token of each author | +0.044 [+0.021, +0.067] | +0.015 [-0.013, +0.041] |
  | first given-name token | +0.056 [+0.019, +0.094] | +0.038 [+0.001, +0.079] |

  - Per bin, up to 32, first surname token: 0.042 to 0.083. The all-paper score: +0.070 vs +0.079.
  - Above 32 the controls are few: 39-134 per bin.
  - The title-specific score is the probe under the true title minus under a same-field false title, averaged over the false titles kept by his reuse rule.
- Data: Zhiqi's repo at f933662, experiment_files/381_stage13/summary_b1_e4b5/probe/perpaper_surname_first_L40.parquet (and perpaper_e4b_parity_L40, perpaper_given_first_L40); groups and bins from 351_stage10/cohort/papers.parquet.
- Reproduce: per paper, the mean of spec_k0..spec_k4 over the false titles not dropped (dropped_0..4); per bin, mean(target) - mean(control) where both have at least 30 papers; weighted as above; team-cluster bootstrap for the intervals.
- Checked: recomputed by zhiqi-progress (2026-11-16); the surname row's point estimates computed twice, independently.
- Not measured: the name-position probe and the H3 same-scale test by bin (their per-paper files are not in his repo).
- Tags: probe, title position, exposure, citation bin, L40
- See also: internals.md 2026-11-16 jlens-spec-by-exposure

### 2026-11-13 post-name-state-by-citation-band
- What was seen: the hidden state at the last token of each name of the model's own answers (teacher-forced after the open question; blocks 40, 44, 48, 52, 56, 60), 5,279 build and tune papers, 25,937 answers (the greedy answer, the 3 sampled lists ranked first by total probability, and up to 3 more sampled lists that name a true author, the last chosen with the true authors), 91,056 stored segments, 87,367 of them a true author (8,455) or a made-up name (78,912) by the panel. A logistic probe per block, 5-fold cross-validation over author blocks; AUC of true vs made-up names.
  Pooled over all names: 0.666 (block 40), 0.729 (44), 0.761 (48), 0.763 (52), 0.752 (56), 0.747 (60); the same probes fit on labels shuffled within papers: 0.62-0.63, 0.65-0.66, 0.66-0.67, 0.67, 0.66, 0.65-0.66 (two shuffles each), so most of a pooled AUC is between papers.
  Known papers, by citation band, block 52 (block 48 in brackets), with the scores that need no state:

  | Names compared | Band | true / made-up names | probe, pooled [95% over papers] | probe, within paper | sampled-answer count, within paper | name's token log p, within paper |
  |---|---|---|---|---|---|---|
  | all answers | <=32 | 986 / 17,023 | 0.709 [0.682, 0.734] (0.681) | 0.653 (0.655), 337 papers | 0.492 | 0.472 |
  | all answers | 33-256 | 1,711 / 16,883 | 0.708 [0.684, 0.730] (0.710) | 0.672 (0.679), 495 papers | 0.545 | 0.508 |
  | all answers | >=257 | 3,879 / 21,454 | 0.745 [0.730, 0.759] (0.750) | 0.722 (0.725), 871 papers | 0.594 | 0.533 |
  | greedy + top only | <=32 | 183 / 14,013 | 0.786 [0.731, 0.830] (0.715) | 0.672 (0.684), 77 papers | 0.715 | 0.600 |
  | greedy + top only | 33-256 | 411 / 12,545 | 0.725 [0.682, 0.764] (0.719) | 0.671 (0.674), 179 papers | 0.684 | 0.587 |
  | greedy + top only | >=257 | 1,244 / 14,867 | 0.765 [0.749, 0.785] (0.764) | 0.731 (0.714), 424 papers | 0.726 | 0.617 |

  Known papers, band <=32, made-up names that are a true author of another build or tune paper by surname + initial (3,281): probe block 52 pooled 0.672 [0.639, 0.701], within paper 0.614; the other made-up names (13,742): 0.718 [0.692, 0.747], 0.667. Band >=257: 0.722 / 0.689 and 0.750 / 0.731.
  Within ONE answer that holds both a true and a made-up name (computed from names.csv, not in auc.csv; mean over answers, 95% bootstrap over answers), known papers: band <=32 (860 answers): probe block 52 0.653 [0.627, 0.678], sampled-answer count 0.687 [0.666, 0.710], token log p 0.645 [0.622, 0.671], position 0.469; band 33-256 (1,456): 0.692, 0.722, 0.657, 0.487; band >=257 (2,827): 0.731, 0.782, 0.678, 0.501.
  The paper's top-scored distinct name is a true author (known papers with both kinds among their stored names; from names.csv): band <=32, 337 papers: probe block 52 24.3%, count 11.6%, token log p 14.5%, a random name 10.4%; greedy + top only, 77 papers: 39.0%, 39.0%, 27.3%, 16.2%; band >=257, 871 papers: 42.0%, 26.1%, 26.3%, 15.8%.
- Data: experimental/data/runs/name_state/2026-11-13_qwen3-32b_build-tune-own-answers-read (auc.csv, names.csv, kinds.csv; run.json in git with `probe_null`, the tables on Hugging Face), from name_state/2026-11-13_qwen3-32b_build-tune-own-answers (rows and 5 state files on Hugging Face); Qwen3-32B; inputs experimental/data/inputs/name_state/ (gen-select's group run of 100 answers at T=0.7, BiPO's pairs files); split v3 build and tune, no test paper.
- Reproduce: experimental/scripts/name_state/read.py --run name_state/2026-11-13_qwen3-32b_build-tune-own-answers (experimental/jobs/name_state_read.job); the table's rows are auc.csv's rows group known, made_up all, answers all or greedy+top. The within-answer and top-scored-name numbers: a scratch computation by method-v4 on names.csv (group by answer_id, or by paper_id with the highest score per distinct name).
- Checked: computed by method-v4 (2026-11-13) on the cluster (hq task 56, a GPU for the 90 probe fits); the smoke run's states and labels read by hand; one stored state recomputed in the test on a tiny model.
- Not measured: the within-paper AUCs' intervals in auc.csv (the scratch bootstrap over papers gives, band <=32 all answers, probe block 52 0.653 [0.626, 0.680]); a probe on several scores together; states before a name; a non-linear probe; names of answers at other temperatures; whether a made-up name marked "elsewhere" is the same person; test papers.
- Tags: hidden state, probe, post-name, true vs made-up, known, citation band, build, tune, sample count, token probability
- See also: internals.md 2026-10-22 e6-pre-post-name; selection.md 2026-11-13 reverse-and-forward-title-specific-known-tune; selection.md 2026-11-01 name-score-auc-per-person

### 2026-11-13 bipo-vector-over-epochs
- What was seen: BiPO training, 20 epochs, five runs (rewritten at L24, L32, L52; verbatim at L24, L52), checked after each epoch on the known tune pairs (560 rewritten, 566 verbatim). Eval loss (0.693 at v = 0) at epochs 1 / 10 / 20: rewritten L24 0.650 / 0.513 / 0.499, L32 0.642 / 0.492 / 0.478, L52 0.675 / 0.573 / 0.556; verbatim L24 0.505 / 0.224 / 0.206, L52 0.571 / 0.267 / 0.242; the lowest at epoch 18 to 20 in every run. Cosine of an epoch's vector with the epoch-20 vector: 0.84 to 0.99 at epoch 1, 0.958 to 0.998 at epoch 5, 0.997 to 1.000 at epoch 10. Vector length at epoch 20: 23.1, 24.4, 23.8, 28.7, 42.0 (12.7%, 11.8%, 4.7%, 15.2%, 8.2% of the median hidden-state length over CAA's positions). Cosine between the rewritten and the verbatim epoch-20 vectors of one layer: 0.66 (L24), 0.68 (L52). Cosine with CAA's mean vector of the layer (full2_knr): 0.018 to 0.046. Under +v at epoch 20 the mean log p of y+ changes by +3.50 (rewritten L24, from -42.7), +2.64 (rewritten L52), +6.72 (verbatim L24, from -49.2), +6.38 (verbatim L52); that of y- by -0.75, -0.40, -6.78, -9.65. Share of pairs with d x margin > 0 under +v at epoch 20: 0.89, 0.86, 1.00, 1.00.
- Data: bipo/data/runs/train/2026-11-13_qwen3-32b_{rewritten-wb-L24, rewritten-L32, rewritten-L52, verbatim-L24, verbatim-L52}: epochs.csv, eval_pairs.jsonl, vectors/vector_ep<k>.pt (the cluster clone and the Hugging Face backup; the same numbers on W&B, project bipo).
- Reproduce: the columns eval_loss, v_norm, rel_norm, cos_caa, eval_dlogp_pos_plus, eval_dlogp_neg_plus, eval_agree_plus of epochs.csv; the cosines from the saved vectors.
- Checked: recomputed by bipo (2026-11-13) from the files; the cosines with epoch 20 and between versions computed from the vectors.
- Not measured: layers 16 and 40 (still training); other seeds.
- Tags: BiPO, train, L24, L32, L52, cosine, eval loss
- See also: interventions.md 2026-11-13 bipo-tune-known-m-hr2

### 2026-11-05 per-bin-diff-means-vs-the-rest
- What was seen: over the 3,446 build papers of known + notsure + recalled (per-paper C1 differences of full_knr), the cosine between a citation bin's mean difference and the mean of the other papers is, at layer 24, 0.975 (bin 0-2, 221 papers), 0.982 (3-4), 0.987 (5-8), 0.996-0.999 (9-16 to 1025-2048), 0.997 (2049-4096, 159), 0.992 (4097+, 62); over layers 24-48, 0.961-0.999 for every bin; at layer 63, 0.939 (4097+) to 0.999. The same cosine for 2,000 random subsets of a bin's size has, at layers 24-48, mean 0.980-1.000 and 2.5% quantile 0.963-0.999 (the small bins' nulls are the widest: 4097+ at layer 24, 0.977-0.994); a bin sits below its own 2.5% quantile in 131 of the 325 (bin, layer) cells of layers 24-48, by 0.000-0.028: bins 0-2, 3-4 and 5-8 at every layer from 24 on, 9-16, 17-32 and 1025-2048 from layer 41 on, 33-64, 65-128, 513-1024, 2049-4096 and 4097+ from layers 43-44 on, 129-256 at layer 45 and from 47 on, 257-512 at layer 46 only. The groups at layer 24: known (2,840) 0.993, recalled (109) 0.982, notsure (497) 0.958; over layers 24-48 known 0.989-0.997, recalled 0.964-0.989, notsure 0.937-0.989; notsure at layer 20: 0.463. At layers 0-17 the random subsets' mean cosine with the rest is -0.69 to 0.10 for the bins' sizes (-0.76 to 0.12 over every subset; at layer 8, -0.56 to -0.23 across the subsets; at layer 16, 0.03 to 0.08) and 0.23-0.83 at layers 18-20; it passes 0.9 at layer 21 for 15 of the 16 subsets and at layer 24 for bin 4097+. The bins at layer 16: 0.06 to 0.61; 9 of the 13 are above their own null's 97.5% quantile (0.24-0.29), bins 0-2 (0.208), 3-4 (0.091), 5-8 (0.058) and 17-32 (0.127) are not.
- Data: data/runs/analysis/2026-11-05_qwen3-32b_direction-cosines/e7.csv (columns cosine_leave_out, null_mean, null_low, null_high; cosine_all is the cosine with the mean of all papers, 0.977-1.000 at layer 24); differences from vectors/caa/2026-10-18_qwen3-32b_full_knr/diffs_c1.pt (the run full2_knr was built from), bins from data/prepared/papers_9108.csv, groups from the differences file; Qwen3-32B; split v3 build; the two-option question's answer letter.
- Reproduce: scripts/analysis/run.py --exp config/experiments/analysis_direction_cosines.yaml (job 11650229, code e556b2e; a CPU job on the cluster: the differences are git-ignored).
- Checked: recomputed by caa-next (2026-11-05) from the run's table. The code review of the same day found the first version's ranges too narrow ("0.975-0.999 at layers 24-48", "null 0.995-0.999", "0.01-0.04 below", "the others from layers 41-46 on", "layers 0-20"), its second read the null's early-layer range, the layer-16 claim and two bins' layers, its third the unlabelled layer-8 and layer-16 numbers; each corrected from the table.
- Not measured: cosines between two bins directly (every row is one bin against the rest); the bins of the tune or test papers; whether a per-bin vector steers differently (no steering run).
- Tags: layers 0-63, citation bins, known, notsure, recalled, build, cosine, C1
- See also: internals.md 2026-11-05 recall-direction-vs-caa-vectors; docs/discussions/literature/report_dynamic_steering.md (the first build's wmean vs the mean, cosine 0.96 at L24); analysis/2026-10-17_qwen3-32b_v3-belief (the pilot's low- and mid-bin vectors, 0.993-1.000 at L24/32/48)

### 2026-11-05 recall-direction-vs-caa-vectors
- What was seen: in the E6 states of 259 known build papers' mixed answers (345 true names, 1,239 made-up names; 217 and 1,110 at list position 2 or later), the direction mean(hidden state of the true names) - mean(hidden state of the made-up names) has a cosine with the full2_knr mean vector between -0.14 and +0.25 over 64 layers x 3 read positions x 2 subsets (all names; position 2+): at the token before the name (all names), -0.04 to 0.15 over layers 24-48 with the mean vector (-0.05 to 0.16 over the four vectors; 0.020 at layer 24, -0.006 at 32, 0.108 at 40, 0.152 at 48), 0.115 at 63; at the name's first token, -0.009 (24), 0.067 (40); at its last token, 0.067 (24), 0.118 (40), 0.225 (layer 4); the largest, 0.247, at the last token, layer 55, position 2+. median and wmean stay within 0.007 of mean at layers 24-48 (layer 24 before: 0.020 / 0.023 / 0.020) and differ by more than 0.01 in 128 and 113 of the 384 cells elsewhere (by up to 0.226 and 0.141; their extremes -0.10 to 0.25); pca runs from -0.30 to 0.48, its largest at the last token, position 2+, layers 62 and 63 (0.471, 0.481; the mean vector there 0.210, 0.203), and -0.296 before the name at layer 63 (the mean vector: -0.170 before the name at layer 63, all names, is pca's value too; the mean vector's is 0.115). Under 2,000 within-paper permutations of the kinds, the cosine's mean is -0.10 to +0.20 by cell and its 97.5% quantile reaches 0.152 (before, layer 48), 0.230 (last, layer 55, position 2+), 0.385 (pca, last, layer 62, position 2+). The mean vector's real cosine lies outside the null's 2.5%-97.5% interval in 109 of 384 cells (81 above, 28 below): all names, before 19 of 64 layers, first 16, last 35; position 2+, before 4, first 1, last 34; the excess over the 97.5% quantile is at most 0.08 (last token, layer 4: 0.225 vs 0.145; layer 48 before: 0.152 vs 0.152). pca is outside in 103 cells, above at layers 62-63 (last, position 2+: 0.471 vs 0.385, 0.481 vs 0.328). The direction's norm against the vector's natural norm: 2.8 (layer 24, before), 3.1 (40), 0.44 (48), 0.37 (56).
- Data: data/runs/analysis/2026-11-05_qwen3-32b_direction-cosines/e7_recall.csv (cosine, null_mean, null_low, null_high, direction_norm, natural_norm); states from analysis/2026-10-21_qwen3-32b_recall-states-known/e6_hidden.pt, vectors from vectors/caa/2026-10-18_qwen3-32b_full2_knr; Qwen3-32B; split v3 build, known; the open question's own greedy answers, teacher-forced.
- Reproduce: as the entry above (the same job writes both tables).
- Checked: recomputed by caa-next (2026-11-05) from the run's table; the coordinator's read of the same table (2026-11-05) found the first version's range (-0.10 to +0.23, "at or inside the null") too narrow: corrected here.
- Not measured: the direction against a vector built from these states themselves; its separation of true from made-up names (E6's probes: AUC 0.685 before the name, docs/discussions/analysis/README.md E6); any push along it; why pca parts from the other aggregations at layers 62-63 (experiment_design.md step 4: pca's cosine with the mean vector is 0.47-0.97 at layers 24+).
- Tags: layers 0-63, before / first / last token, true vs made-up names, known, build, cosine, E6, pca
- See also: internals.md 2026-11-05 per-bin-diff-means-vs-the-rest; docs/discussions/analysis/README.md E6, E7

### 2026-11-01 jlens-target-below-control-l48
- What was seen: at name positions, the J-Lens target-minus-control title-specific signal (within citation bin) is below 0 at L48-L54:
  - L48: -0.037 (fitA), -0.044 (public), -0.054 (self100), every 95% interval below 0;
  - public J-Lens: -0.050 (L50), -0.043 (L52), -0.023 (L54);
  - it crosses 0 at L55-L56 and reaches +0.23 at L62.
  Under the logit lens the same difference is never below 0 at L24-L62 (+0.003 to +0.007 at L24-L50).
  A lens fitted on 40 author prompts (Stage 12 F2) gives -0.041 to -0.062 at L44-L52, -0.001 at L56 and +0.238 at L62.
- Data: Zhiqi's repo at 181fd86, experiment_files/351_stage10/summary_title/B_spec_target_vs_control_within_bin.csv (3,734 target and 2,182 control papers in 10 bins); 371_stage12/reports/stage12_report.md table F2 (a sample).
- Reproduce: column spec_mean_nlr_diff by readout and layer.
- Checked: their claim (Zhiqi); read in the CSV and the report by zhiqi-progress (2026-11-01).
- Not measured: why the J-Lens readouts and the logit lens differ at L48-L54.
- Tags: J-Lens, logit lens, L48-L54, target, control
- See also: internals.md 2026-10-31 jlens-late-title-signal

### 2026-11-01 jlens-title-knockout
- What was seen: when every position after the title is blocked from attending to the title tokens from layer l to the end, the share of the title-specific signal lost is 0.83 (from L0), 0.71 (L24), 0.37 (L32), 0.14 (L40), 0.06 (L48), 0.02 (L50) and at most 0.007 from L52.
  When only the name positions (":" and names) are blocked, 0.15 is lost from L0, 0.12 (L24), 0.05 (L48) and at most 0.007 from L52.
- Data: Zhiqi's repo at 181fd86, experiment_files/361_stage11/reports/stage11_report.md tables E2 and E2n (column "all"; 593 target + 593 control papers).
- Reproduce: their Stage 11 E2, E2n.
- Checked: their claim (Zhiqi); read in the report by zhiqi-progress (2026-11-01).
- Not measured: with our chat template.
- Tags: attention knockout, title
- See also: internals.md 2026-10-31 jlens-name-patching

### 2026-11-01 jlens-attn-mlp-tail
- What was seen: copying ONE component's output at one layer, over the whole post-title tail, from the true-title run into the false-title run, the share of the score gap recovered:

  | Layer | Attention | MLP |
  |---|---|---|
  | L8-L44 | at most 0.023 (L24) | at most 0.009 |
  | L48 | 0.231 | 0.068 |
  | L52 | 0.109 | 0.178 |
  | L56 | 0.058 | 0.224 |

- Data: Zhiqi's repo at 181fd86, experiment_files/371_stage12/reports/stage12_report.md table P2 ("all papers" per its heading; the count is not stated).
- Reproduce: their Stage 12 P2.
- Checked: their claim (Zhiqi); read in the report by zhiqi-progress (2026-11-01).
- Not measured: the name positions alone; layers between the listed ones.
- Tags: patching, attention, MLP
- See also: internals.md 2026-10-31 jlens-name-patching

### 2026-11-01 jlens-author-chain
- What was seen: scoring the authors as a chain ("Authors: A1, A2, ...") instead of each alone after "Authors:":
  - Author 2: target +0.173, control +0.118.
  - Author 3: target +0.229, control +0.164.
  - Authors 4 and later: target +0.234, control +0.183.
  - Their title-specific signal (true title minus the mean of 5 false titles) falls at the same time. Target: 0.454 -> 0.405 (author 2), 0.421 -> 0.260 (4th and later). Target minus control: 0.194 -> 0.151 (author 2), 0.169 -> 0.114 (4th and later).
  - Author 1: unchanged by construction (target spec 0.531).
- Data: Zhiqi's repo at 181fd86, experiment_files/361_stage11/reports/stage11_report.md table E3 (model output, log10(1/rank), teacher-forced true authors).
- Reproduce: their Stage 11 E3.
- Checked: their claim (Zhiqi); read in the report by zhiqi-progress (2026-11-01).
- Not measured: chains whose earlier names are wrong (the model's own answers).
- Tags: author order, teacher forcing
- See also: internals.md 2026-10-22 e6-pre-post-name

### 2026-11-01 jlens-title-state-task-independent
- What was seen: Stage 13 M3, 9,108 papers, prompts asking for authors, year or field. Probes read from the last title token transfer between prompts with ratio T (cross-prompt over within-prompt):
  - L16-L40: 0.92-0.95 for year, 0.92-0.96 for log citations, 0.99 for field;
  - at ":", T for year and log citations is at most +0.04 at every layer L4-L63, mostly below 0; for field, 0.24-0.58.
  Stage 13 X1, their test part of 582 papers: the first author's score is restored when A's title states are taken from a prompt asking for the year or field, R 0.92-0.99 at L24-L40 (authors prompt 0.92-0.99, a random other paper -0.10 to -0.01). At L48 R falls to 0.40-0.42.
- Data: Zhiqi's repo at 181fd86, experiment_files/381_stage13/reports/m3_report.md (tables title_last, colon) and x1_report.md (test).
- Reproduce: their Stage 13 M3, X1.
- Checked: their claim (Zhiqi); read in the reports by zhiqi-progress (2026-11-01).
- Not measured: with our chat template; whether the probes read the same features on our prompt.
- Tags: title position, probes, transfer
- See also: internals.md 2026-10-31 jlens-name-patching

### 2026-10-31 shuffled-vectors-orthogonal
- What was seen: each of the 10 label-shuffled vectors of the known + notsure + recalled vectors run has cosine within 1e-6 of 0 with that run's mean vector, at every layer 0-63.
- Data: data/runs/vectors/caa/2026-10-18_qwen3-32b_full2_knr/vectors_mean.pt, vectors_shuffled1.pt ... vectors_shuffled10.pt; the run's README (manifest.csv natural_norm: "a shuffled vector's after its real component was removed").
- Reproduce: cosine per layer of the stored vectors (largest |cosine| 8.2e-07).
- Checked: recomputed by results (2026-10-31).
- Not measured: cosine of the shuffled vectors with the median, wmean and pca vectors.
- Tags: vectors, shuffled, cosine
- See also: internals.md 2026-10-18 vector-cosines

### 2026-10-31 jlens-name-patching
- What was seen: copying one layer's state from the true-title run into the run with a false title (false_0), the share of the score gap recovered:
  - name positions only: 0.612 (L48), 0.847 (L52), 0.878 (L56);
  - every position after the title (the "aligned tail"): 0.077 (L24), 0.291 (L40), 0.825 (L48), 0.996 (L52);
  - ":" alone: 0.005 (L32), 0.074 (L48), 0.172 (L52), 0.130 (L56).
- Data: Zhiqi's repo at 181fd86, experiment_files/371_stage12/reports/stage12_report.md table P1 (name positions, ":") and 361_stage11/reports/stage11_report.md table E1 (aligned tail, column "all"; 593 target + 593 control papers). Qwen3-32B; score = log10(1/rank) of the true name token under teacher forcing; a plain completion prompt ending in "Authors:".
- Reproduce: their Stage 11 E1 and Stage 12 P1.
- Checked: their claim (Zhiqi), read by zhiqi-progress.
- Not measured: with our chat template; on names the model writes itself.
- Tags: patching, L48, L52, L56, name position
- See also: interventions.md 2026-10-26 late-layer-push-breaks

### 2026-10-31 jlens-late-title-signal
- What was seen: the title-specific signal at name positions (true title minus the mean of 5 false titles, per group) at L24-L48:
  - logit lens: at most 0.007;
  - public J-Lens: at most 0.038.
  It rises from L50 (logit lens 0.02 in both groups) and climbs most at L57-L61. At L62 (public J-Lens): target +0.56, control +0.24.
  Target minus control within citation bin:
  - logit lens: +0.007 (L50), +0.065 (L56), +0.178 (L60), +0.229 (L62);
  - model output: +0.207 [0.196, 0.220].
- Data: Zhiqi's repo at 181fd86, experiment_files/351_stage10/summary_title/A_group_layer.csv (readouts logit, jlens_public) and B_spec_target_vs_control_within_bin.csv; also his slides 22-25 in the deck "Capstone-Research result"; all 9,108 papers; target 4,621, control 2,220.
- Reproduce: the two CSVs, columns spec_mean_nlr_mean and spec_mean_nlr_diff.
- Checked: their claim (Zhiqi); the values above read in the two summary CSVs by zhiqi-progress (2026-11-01), not recomputed from raw rows (not in their repo).
- Not measured: the same signal on made-up or misattributed names.
- Tags: J-Lens, title-specific, late layers
- See also: internals.md 2026-10-22 e6-pre-post-name

### 2026-10-31 push-share-of-state
- What was seen: as a share of the layer's typical hidden-state norm, 2x the natural norm of the full2_knr mean vector is 0.12% at L16, 15.4% at L24 and 125% at L48; 1x is 63% at L48, 47% at L56, 46% at L60; layers 0-20 never got more than 6.7% at any strength, layers 43-63 never less than 33.5% (L43 at 1x).
- Data: data/runs/vectors/caa/2026-10-18_qwen3-32b_full2_knr, manifest.csv and typical_norm.csv.
- Reproduce: strength x natural norm / typical norm, per layer.
- Checked: computed by Codex (docs/discussions/codex/design/2026-10-26_codex_three_research_directions.md 1.2) and recomputed by caa-next (2026-11-01).
- Not measured: -
- Tags: dose, natural norm
- See also: interventions.md 2026-10-26 late-layer-push-breaks

### 2026-10-22 e6-pre-post-name
- What was seen: in the model's own mixed answers (259 known build papers: 345 true, 1,272 made-up names), the hidden state before a name separates true from made-up with AUC 0.685 at best (L22), below the list-position baseline 0.728; after the name, 0.84 (around L50).
- Data: data/runs/analysis/2026-10-21_qwen3-32b_recall-states-known; Step 1 answers of filter/2026-10-15_qwen3-32b_v3-measure-a100, teacher-forced.
- Reproduce: the run's AUC tables (5-fold, every name of a paper in one fold).
- Checked: read in docs/discussions/analysis/README.md E6, not recomputed.
- Not measured: real-but-misattributed names as a separate class.
- Tags: E6, probe, before/after name
- See also: selection.md 2026-11-01 name-score-auc-per-person

### 2026-10-18 vector-cosines
- What was seen: cosine with the mean vector of known + notsure + recalled, per layer: at L24+ wmean 0.99-1.00, median 1.00, the mean of known alone 1.00, of known + notsure 1.00, pca 0.47-0.97; at L0-16 wmean 0.47-0.91, median 0.11-0.43, pca 0.04-0.29, known alone 0.58-0.92.
- Data: data/runs/vectors/caa/2026-10-18_qwen3-32b_full2_knr, _full2_kn, _full2_k.
- Reproduce: cosines of the stored vectors per layer.
- Checked: read in docs/experiment_design.md step 4, not recomputed.
- Not measured: cosines between single papers' differences.
- Tags: vectors, cosine, aggregation
- See also: -

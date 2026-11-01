# Internals: hidden states, attention, lenses, probes, vectors

Hidden states, attention, logit lens and J-Lens, probes, layer-wise readouts, vector norms and cosines. Format and
rules: [README.md](README.md).

### 2026-10-31 shuffled-vectors-orthogonal
- What was seen: each of the 10 label-shuffled vectors of the known + notsure + recalled vectors run has cosine within 1e-6 of 0 with that run's mean vector, at every layer 0-63.
- Data: data/runs/vectors/caa/2026-10-18_qwen3-32b_full2_knr/vectors_mean.pt, vectors_shuffled1.pt ... vectors_shuffled10.pt; the run's README (manifest.csv natural_norm: "a shuffled vector's after its real component was removed").
- Reproduce: cosine per layer of the stored vectors (largest |cosine| 8.2e-07).
- Checked: recomputed by results (2026-10-31).
- Not measured: cosine of the shuffled vectors with the median, wmean and pca vectors.
- Tags: vectors, shuffled, cosine
- See also: internals.md 2026-10-18 vector-cosines

### 2026-10-31 jlens-name-patching
- What was seen: patching the true-title state into the name positions recovers 0.612 (L48), 0.847 (L52) and 0.878 (L56) of the score gap; patching every position after the title at L24 recovers 0.08; patching ":" alone recovers 0.005 at L32, 0.074 at L48, 0.17 at L52.
- Data: Zhiqi's repo at 181fd86, stage12_report.md, table P1; Qwen3-32B; score = log10(1/rank) of the true name token under teacher forcing; a plain completion prompt ending in "Authors:".
- Reproduce: their Stage 12.
- Checked: their claim (Zhiqi), read by zhiqi-progress.
- Not measured: with our chat template; on names the model writes itself.
- Tags: patching, L48, L52, L56, name position
- See also: interventions.md 2026-10-26 late-layer-push-breaks

### 2026-10-31 jlens-late-title-signal
- What was seen: the title-specific signal (true title minus the mean of 5 false titles) is about 0 for both groups up to L48 and rises from L56; at L62, target +0.56, control +0.24; target minus control within citation bin +0.21 to +0.23 at L62 and at the output; under the logit lens +0.007 at L50, +0.07 at L56, +0.18 at L60, +0.23 at L62.
- Data: Zhiqi's slides 22-25 in the deck "Capstone-Research result" and his repo's summary_title/ files; all 9,108 papers; target 4,621, control 2,220.
- Reproduce: their summary_title/A_group_layer.csv and B_spec_target_vs_control_within_bin.csv.
- Checked: their claim (Zhiqi); the L62 target-control +0.207 [0.196, 0.220] read by zhiqi-progress in their summary CSV.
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

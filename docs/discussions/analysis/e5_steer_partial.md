# E5: partial looks at a steering run while it is written

The entry E5 of the analysis plan (README.md in this folder): the question, how it is computed and the current
conclusion are there; this file holds one section per look, newest last. A look is one analysis run; it never
rewrites an earlier one (a finished run is never changed), so every look's numbers stay in its own folder under
data/runs/analysis/.

## How a look is run and named (user, 2026-10-19)
- One look = one CPU job on the cluster (the shard rows are in the clone only), with the config of the steer run:
  `scripts/cluster/submit.sh --gpu none --hours 1 --mem 32G --name analysis-steer-partial scripts/analysis/run.py --exp config/experiments/analysis_steer_partial_<steer tag>.yaml --tag steer-partial-<steer tag>-L<layers>`
- The tag names the steer run and the layers that look adds, so the looks of every steering batch stay apart:
  `steer-partial-full2_knr-L28` = the look at steer run full2_knr that adds layer 28; several layers:
  `-L28-36`; the same layers read again (e.g. after a re-run): `-L28b`. Looks 1-10 below were named by count
  (`-2` ... `-10`) before this rule.
- After each look: a new section here (date, run folder, cells read, layers added, what is new, with numbers), and
  the current conclusion in README.md's E5 row is updated (only the conclusion; the details stay here).

Terms used below: M = true authors named in the open answer (per paper); Info = M / true authors; a cell = layer x
strength; each cell has 4 real vectors (mean, wmean, median, pca of the known + notsure + recalled build papers)
and 5 controls (4 random directions of the same norm + 1 label-shuffled vector); "above all controls" = the vector's
effect beats all 5 controls of its cell (by chance about 1 in 6). Baselines on the tune papers of split v3
(no push): known (566 papers) M 0.078, Info 0.035; recalled (54) M 1.69; unknown (1,114) M 0.007.

## Steer run full2_knr (steer/2026-10-18_qwen3-32b_full2_knr)

### Look 1: 2026-10-18 23:35, 8 cells (layer 0 all strengths, layer 32 at 1x-2x)
Run: analysis/2026-10-18_qwen3-32b_steer-partial-full2_knr (73 of 3,457 settings finished).
No real vector above its cell's controls.

### Look 2: 2026-10-19 01:55, 18 cells (+ layer 16, layer 32 complete)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-2 (165 settings).
No real vector above its cell's controls. Layer 32, 4x-8x: random directions raise known M as much as the vectors
(controls +0.018 to +0.034 per paper, max +0.060; vectors +0.009 to +0.030); the vectors write fewer names
(-0.27 to -0.32), the controls about the same; at 16x the answers break (+2 names, M down).

### Look 3: 2026-10-19 02:53, 24 cells (+ layer 48)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-3 (218 settings).
Layer 48: from 2x the vectors leave no names at all (-4.5 names, M and Info to 0); the controls do the same from 6x
(at 2x-4x they add 2-3 names, M to 0). Over 24 cells: 11 of 96 vectors above all controls on known M (chance 16).

### Look 4: 2026-10-19 04:18, 30 cells (+ layer 8)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-4 (273 settings).
Layer 8: no push moves known M by more than +0.012 per paper (7 more true authors over 566 papers; controls reach
+0.011); Info within -0.005 to +0.001; every push, controls included, writes 0.05-0.23 fewer names.
Over 30 cells: 13 of 120 (chance 20).

### Look 5: 2026-10-19 05:46, 36 cells (+ layer 24)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-5 (329 settings).
Layer 24, the first layer where the vectors stand above their controls: known M +0.019 to +0.051 per paper from 2x
on; controls +0.009 at 2x (max +0.014) and +0.008 at 16x (max +0.025), but +0.027 to +0.028 at 6x-8x (max
+0.044), so 2x and 16x separate cleanly and 6x-8x do not. Known Info at 2x +0.008 to +0.012, controls at most
+0.002. The vectors write fewer names, not more (n_names -0.05 to -0.10 at 2x, made-up names down as much): not
"the model names more people". Recalled papers lose true authors under every push (2x: vectors -0.11 to -0.15,
controls -0.06); unknown papers do not move. 16 of 24 vectors above all controls (chance 4), but at layers 24+ the
4 aggregations are nearly one direction (cosine 0.99-1.00 but pca): about 6 independent cells, not 24.
Over 36 cells: 29 of 144.

### Look 6: 2026-10-19 07:04, 42 cells (+ layer 40)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-6 (380 settings).
Layer 40: no vector above all controls (0 of 24); the controls raise known M as much or more (4x-8x: +0.034 to
+0.045; vectors +0.009 to +0.042) and do it by writing more names (n_names +0.3 to +1.0 at 4x-8x, +7.4 at 16x;
vectors +0.3 to +1.0, +3.6): the "names more people" artifact. Over 42 cells: 29 of 168 (chance 28).

### Look 7: 2026-10-19 08:23, 48 cells (+ layer 56)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-7 (435 settings).
Layer 56: every push breaks the answers, vectors and controls alike: known M falls at 1x (-0.009 to -0.026) and to 0
from 4x (recalled papers lose all 1.69 too); names written fall by 3.5-4.7 from 4x. The 6 of 24 vectors above
their controls (1x-2x) only lose less. Over 48 cells: 35 of 192 (chance 32).

### Look 8: 2026-10-19 09:45, 54 cells (+ layer 4)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-8 (489 settings).
Layer 4: like layers 0 and 8, nothing (vectors -0.011 to +0.011 per paper on known M, controls up to +0.011; Info
within -0.006 to +0.003); 2 of 24 above all controls. Over 54 cells: 37 of 216 (chance 36).

### Look 9: 2026-10-19 11:07, 60 cells (+ layer 12)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-9 (543 settings).
Layer 12: nothing (vectors -0.004 to +0.019 on known M, the +0.019 one pca at 16x alone; controls up to +0.011;
Info within -0.005 to +0.003); 5 of 24 above all controls. Over 60 cells: 42 of 240 (chance 40).

### Look 10: 2026-10-19 12:30, 66 cells (+ layer 20)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-10 (597 settings).
Layer 20, a neighbour of 24: a weak trace only, not layer 24's effect: known M +0.004 to +0.019 per paper (layer
24: +0.03 to +0.05), above all controls only at 8x (all 4 vectors +0.012 to +0.016, controls at most +0.009) and
wmean at 16x (+0.019); at 2x, where layer 24 was clearest, nothing (-0.004 to +0.011, controls up to +0.011); Info
within -0.006 to +0.003; fewer names written as before; 7 of 24 above all controls. So layer 24's effect does not
extend down to 20; layer 28 is the last neighbour to check. Over 66 cells: 49 of 264 (chance 44).

### Look 11: 2026-10-19 18:40, 72 cells (+ layer 28)
Run: analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-L28 (first look named by its layer).
Layer 28, the other neighbour of 24: like layer 20, not layer 24's effect. Known M: at 2x the controls beat the
vectors (vectors +0.009 to +0.014 per paper, controls +0.021, max +0.042); only at 8x are all 4 vectors above all
controls (+0.030 to +0.037, controls at most +0.027); at 16x the answers break (M -0.007 to -0.014, +1.3 to +2.0
names written). Info follows M (8x: +0.009 to +0.012, controls at most +0.007). Recalled papers lose true authors
under every push, as at 24; unknown papers do not move. 4 of 24 vectors above all controls.
So the clean 2x and 16x gaps of layer 24 appear at neither 20 nor 28; what the three layers share is a gap at 8x
(all 4 vectors above all controls at 20 and 28, 2 of 4 at 24), small (+0.01 to +0.02 per paper over the best
control). Over the 72 cells 53 of 288 above all controls (chance 48).

The first submission of the steer run ended at 13:03-13:07 on 2026-10-19 (622-655 settings a shard; layer 28 not
complete); the A100 run then stopped by choice at its 12 layers (docs/runs/gpu_log.md).

### Look 12: 2026-10-21 08:26 EDT, the H200 run, 10 cells (layer 26; layer 22 at 1x-6x)
Run: analysis/2026-10-21_qwen3-32b_steer-partial-full2_knr_h200-L26, reading steer/2026-10-19_qwen3-32b_full2_knr_h200
(the 52 layers the A100 run left, its own unpushed baseline on the H200: known M 0.076 per paper, A100 0.078), 98
settings finished in all 4 shards. Each cell is judged against its own 5 controls (no pooling: user, 2026-10-19).
Layer 26, the neighbour of 24 the A100 run did not reach: not layer 24's effect. Known M: the vectors +0.007 to
+0.048 per paper at 1x-8x, but the random directions as much (control mean +0.011 at 1x to +0.035 at 4x, max
+0.050); at 2x, where layer 24 was clearest, vectors +0.012 to +0.021 against controls +0.020 (max +0.028). Above
all 5 controls: median and wmean at 1x (+0.023, +0.018; controls at most +0.016) and pca at 16x (+0.028; at most
+0.014), 3 of 24. Names written: at 6x-8x the vectors write fewer (-0.10 to -0.20 per paper, pca -0.04 to +0.03)
while the controls write more (+0.08); at 16x every push writes 1.0 to 1.6 more names. Recalled papers (54) lose
true authors from 2x, and the vectors more than their controls (2x: -0.04 to -0.11 per paper, controls -0.004).
Layer 22 (8x and 16x not finished): known M vectors 0 to +0.019, controls +0.005 to +0.011 (max +0.012); the mean
vector above all controls at 1x, 4x and 6x (+0.012, +0.016, +0.019), wmean at 4x, median at 6x: 5 of 16, a gap of
at most +0.007 over the best control; nothing at 2x; recalled papers barely move.
So 26 joins 20 and 28: layer 24's 2x gap does not appear next to it (on another card, so not a direct comparison;
layer 24 is not run on the H200). Over these 10 cells 8 of 40 vectors above all controls (chance about 7).
Next look: when layer 22's 8x and 16x and layer 60 are finished in all 4 shards.

### Look 13: 2026-10-26, both runs as one look, 16 layers, with HR2
Run: analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16 (config analysis_steer_partial_full2_knr_both.yaml,
metrics now with hr2; run on the laptop from the shard folders fetched from the Hugging Face backup). 96 cells finished:
A100 layers 0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56 and H200 layers 22, 26, 36, 60, each against its own baseline
(known M 7.8 and 7.6 per 100, HR2 0.984 and 0.985). The A100 run's 6 finished settings at layer 36 (no finished cell) are
left out (code change of 2026-10-26: overlap is judged on finished cells; settings outside a finished cell are dropped).
New: HR2. At layers 24-40 every push, controls included, lowers HR2 by 0.2-1.4 points per 100 known papers; at layer 24
2x the 4 vectors lower it by 0.6-0.7 (intervals below 0), the controls' mean by 0.2 (interval includes 0); layers 48+
raise HR2 (broken answers). Known M as in looks 5-12: layer 24 at 2x +2.8 to +4.2 per 100 (controls' mean +0.9); the
test of that setting: evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24 (+0.48, CI -0.58 to +1.52).

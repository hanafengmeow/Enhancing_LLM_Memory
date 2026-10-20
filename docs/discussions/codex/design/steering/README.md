# The CAA steering runs: results, doubts and variants

**Status:** Opened 2026-10-19. The design is in [../../../../experiment_design.md](../../../../experiment_design.md)
("This round", step 5); each look at a run is in [../../../analysis/e5_steer_partial.md](../../../analysis/e5_steer_partial.md).

## Where things stand (Fact, 2026-10-19)
- A100 run steer/2026-10-18_qwen3-32b_full2_knr: layers 0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56 complete.
  Only layer 24 shows the vectors above their 5 controls on known tune papers (566): M +0.03 to +0.05 per paper at
  2x (controls at most +0.014) and 16x; layers 20 and 28 do not repeat it (look 11).
- H200 run full2_knr_h200 (the other 53 layers and 24 again): queued.

## Variants raised on 2026-10-19 (Proposed, not decided)
| Variant | Point | Note |
|---|---|---|
| Hardest negative only | contrast the true list with the false list the model is most drawn to, not the mean of 3 | the build texts' false lists come from build_pool, not the measure items; a GPU job that stores each list's difference and letter probability lets every variant be built on the CPU |
| Push positions (generated_only, assistant_turn, all) | the fact may be retrieved while reading the title (Geva et al. 2023, recalled) | already in next_steps.md "after the first full run"; the vectors were read at the answer letter, so "all" pushes a letter-position direction onto title tokens |

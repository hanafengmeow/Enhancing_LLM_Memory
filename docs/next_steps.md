# Next steps

What to do next, in order. The design they serve: docs/experiment_design.md. Done items are deleted (git keeps them).
Updated 2026-10-18.

## To do
1. Code for the new split (experiment_design.md step 3): fractions per group in config (notsure and recalled into
   build), notsure in the split. Then build the split on the laptop.
2. Code for the vectors (step 4): one GPU pass over every build paper, then the 12 vectors on the CPU from chosen
   groups and aggregations, with label-shuffled vectors per paper combination.
3. Submit gap (sharded; no code needed) so wmean can be built.
4. Configs for the full steering run (step 5): layers all, strengths 1 2 4 6 8 16, 19 random + 1 shuffled per cell
   shared by the 4 aggregations, batch 64, every tune paper; first known + notsure + recalled with all 4
   aggregations. submit.sh: shards that each run as a chain of 8-hour jobs (shards and chains are refused together
   today).
   With the code of 1-2: rename the label check `known_positive` (it checks the recalled papers' pass rate) to
   `recalled_pass`, with the old name mapped for the finished label run (user, 2026-10-18).
5. Rewrite docs/runs/caa_v3.md (the run sheet still describes plan v3's screens).
6. Ask Shifan Li about the NSF cluster (no queue; how many cards).
7. MLflow: decide option A (export finished runs into a local viewer; docs/discussions/mlflow/).

## Ideas not in the design yet
- Vectors per citation bin group (0-32, 33-512, 513+): maybe later. At layers 24+ the pilot's low- and mid-bin
  vectors were nearly the same (cosine 0.993-1.000, analysis plan E4); at layer 16 not (0.15-0.81).
- A group-balanced mean (each group's mean first, then the groups with equal weight): not thought through yet
  (user, 2026-10-18).
- Vectors from the tightened known papers (a = 4 and p_true >= 0.5): proposed by the assistant, the user has not
  decided.
- Other push positions (generated_only, assistant_turn, all): after the first full run (user, 2026-10-18).
- Random directions drawn with the covariance of the real hidden states, a stricter null than isotropic ones (an
  informal suggestion found on 2026-10-18; not in docs/references).

## Left over from the pilot
- The vectors `a` CPU tail (hit its 2 h limit) and c_high: no longer needed by the design; run only if wanted.
- Leftover code snapshots in ~/elm_jobs after failed or cancelled jobs.

# Next steps

What to do next, in order. The design they serve: docs/experiment_design.md. Done items are deleted (git keeps them).
Updated 2026-10-20.

## To do
1. Watch the H200 steering run (tag full2_knr_h200; shards 11231240, 11231246, 11231249, 11231251, merge 11231252;
   queued since 10-19). Its next submission needs `--run-date 2026-10-19` and `--accept-code-change` with the reason that
   only the offsite backup code (common/offsite, scripts/offsite), two error texts and base.yaml's offsite section changed
   (10-20). Its submission from then on queues the backup job by itself; the run goes to Hugging Face once its merged
   run is complete (docs/offsite_data.md). The A100 run full2_knr stopped at its 12 layers (10-19) and is backed up as
   4 snapshots.
2. The second build of known + notsure and known (vectors_full2_kn, _k; CPU), one after the other.
3. After this round's results: whether to steer known and known + notsure at all (docs/experiment_design.md step 4).
4. Ask Shifan Li about the NSF cluster (no queue; how many cards; the time limit per job).
5. MLflow or Trackio, when BiPO is coded (user, 2026-10-20): no migration; run.json stays the record and the checks.
   A hook in common/runs.py writes each run into MLflow or Trackio (search, charts, BiPO's training curves); its
   database goes into the Hugging Face backup. First compare the two on our runs and let the user choose
   (MLflow has no Hugging Face artifact store; Trackio keeps its data in a private HF dataset; docs/discussions/mlflow/).
6. The configs of plan v3's dropped segments (steer_v3_proxy_*, steer_v3_screen_*, steer_v3_tune, steer_v3_test,
   evaluate_v3_*, vectors_v3_caa, vectors_v3_open_answer) are no longer the plan: remove them only with the user's OK.

Coded on 2026-10-18 (for 1-3): the split's per-group fractions; vectors from chosen groups, without checks, and from
another run's differences; streamed cut-off table and merge; compressed answers; shards that are chains; the configs
vectors_full_knr/_kn/_k.yaml and steer_full.yaml; the check renamed recalled_pass.

## Known limits of the code (from the review of 2026-10-18)
- Research Computing's epilog kills every process of ours on a node when any job of ours there ends (docs/cluster.md):
  the 4 steering shards would kill each other at every task end. `submit.sh --pack` (one job with 4 GPUs) cannot run on
  partition gpu: its QOS allows 1 GPU per job (2026-10-18), and submit.sh now refuses it there. Research Computing could fix
  the epilog (`--node=localhost` matches no node); whether to tell them is the user's.
- evaluate loads every row of a steer run into memory (load_answers): fine for the test run (a few settings); a full
  tune run (about 17 million rows) needs a streamed evaluate first, per setting.
- Partition gpu takes 8 submitted jobs per user, so a full steer run is submitted again by hand every 2 tasks; a chain
  that resubmits itself would remove that.
- The 22 `_rerun` columns are null when re-runs are off and make 44% of an answer row (measured): leaving them out
  would halve the plain size (compression already makes it 12 times smaller).

## Ideas not in the design yet
- **KEY (user, 2026-10-21): the goal is a method paper, not a validation of CAA.** The C1 (CAA) difference is read
  from a multiple-choice question (the true list against a false one, at the answer letter): whatever the
  aggregation or the weight (wmean's margin_all also measures recognition), it averages a recognition signal, which
  is why at layers 24+ every paper's difference points one way (cosine 0.99-1.00) and layer 24's gain carries no
  paper-specific content (per-paper check of layer 24, 2026-10-21: the vectors' rescued papers look like the random
  directions' ones: long lists, big teams, surname + initial matches; notsure never rescued). A direction aimed at
  saying the names must come from the model's own generation: the state just before a true name against the state
  just before a made-up one in its own answers (the user's retrieve-vs-fabricate idea,
  docs/discussions/retrieve_vs_fabricate/; 259 known build answers hold 345 true and 1,283 made-up names). It ties
  to ITI (per-head probes on that state, a push only where the probe says "inventing") and to BiPO (a vector
  trained to raise the true list's likelihood against the model's own wrong answer). Nothing decided yet.
- vLLM (EasySteer) for later steering runs: tested after this round of steering ends (user, 2026-10-18); the research
  agent's first check: the c_low pilot's 3,430 answers in both engines, never mixed in one comparison.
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
- c_high was never built; not needed by the design. The unfinished vectors `a` folder and the old code snapshots were
  deleted from the cluster's clone on 2026-10-18 (user).

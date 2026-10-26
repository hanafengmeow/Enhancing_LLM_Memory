# Next steps

What to do next, in order. The design they serve: docs/experiment_design.md. Done items are deleted (git keeps them).
Updated 2026-10-21.

## To do
1. The H200 steering run steer/2026-10-19_qwen3-32b_full2_knr_h200 (tag full2_knr_h200) is between submissions: at
   13:47 EDT on 10-21 its 4 shards stood at settings 317, 218, 305, 313 of 2,809 (layers 26, 22, 60, 36 finished in
   all 4), no task queued, and the merge job 11273838 refused as it should (shards not complete). Resubmitting is the
   user's call: the command in config/experiments/steer_full_h200.yaml with `--run-date 2026-10-19` and
   `--accept-code-change` (reason: the offsite backup code of 10-20 and the review fixes and refactor of 10-21 changed
   code, no setting of the run). Its shard folders (about 0.7 GB) are in the cluster's clone only: a snapshot backup
   (`scripts/offsite/backup.py --runs <the 4 shard refs>`, a CPU job) is the user's call. Partial looks when a layer is
   finished in all 4 shards (config/experiments/analysis_steer_partial_full2_knr_h200.yaml, `--tag
   steer-partial-full2_knr_h200-L<layers>`), recorded in docs/discussions/analysis/e5_steer_partial.md; due now:
   layers 22 (8x, 16x), 60 and 36. The A100 run full2_knr stopped at its 12 layers (10-19).
2. The recall-states diagnostic (analysis E6, version 3): job 11292065 (an H200 on gpu-short, code 7bc4cb0, no
   smoke test: user), resubmitted 10-21 after 11285284 (code 57634c2) sat 10 h on partition gpu. Its code has
   the review fixes, so its own CPU part is the one read; if the job's push was refused (the laptop pushed
   meanwhile): scripts/cluster/sync.sh first. If it times out in the CPU part, the CPU part again from its stored
   states (`--cpu-only --run-date <its date>`; src/elm/stages/analysis/README.md).
3. After this round's results: whether to steer known and known + notsure at all (docs/experiment_design.md step 4).
4. Jetstream2 (docs/cluster_jetstream2.md: no queue, no time limit, pay per VM hour): Qwen3-32B fits only on its H100;
   before a run the allocation needs H100 quota (0 on 10-22; 121,601 GPU SUs left on 10-26); asking
   is the user's call. If Shifan Li's "NSF cluster" is not Jetstream2, the questions to ask remain (cards, time limit).
5. MLflow or Trackio, when BiPO is coded (user, 2026-10-20): no migration; run.json stays the record and the checks.
   A hook in common/runs.py writes each run into MLflow or Trackio (search, charts, BiPO's training curves); its
   database goes into the Hugging Face backup. First compare the two on our runs and let the user choose
   (MLflow has no Hugging Face artifact store; Trackio keeps its data in a private HF dataset; docs/discussions/mlflow/).

Coded on 2026-10-18 (for 1-3): the split's per-group fractions; vectors from chosen groups, without checks, and from
another run's differences; streamed cut-off table and merge; compressed answers; shards that are chains; the configs
vectors_full_knr/_kn/_k.yaml and steer_full.yaml; the check renamed recalled_pass.

## Known limits of the code (from the review of 2026-10-18)
- Research Computing's epilog kills every process of ours on a node when any job of ours there ends (docs/cluster_explorer.md):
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
- Dynamic steering (advisor, meeting of about 2026-10-23): instead of one static CAA vector, (1) cluster the build
  papers (field or title similarity), one vector per cluster, route a new paper to its cluster; or (2) keep one vector
  per contrast pair and give a new paper the similarity-weighted average (weights sum to 1). Why it fits: at layers 24+
  every aggregation gives one direction (cosine 0.99-1.00) and the test's rescues are the random directions' ones, so a
  static vector carries nothing paper-specific. Literature and fit: docs/discussions/literature/report_dynamic_steering.md
  (closest: MoSV, FineSteer's MoSE, prototype-based steering; none on long-tail name lists; factual gains +1 to +2.4 EM).
  Risk found there: at layers 24+ an average of about 5 papers' differences already has cosine 0.96 with the static mean,
  so idea 2 may collapse to CAA; a CPU check on the stored per-paper differences (diffs_c1.pt, 2.26 GB, in the cluster
  clone and the Hugging Face backup; fetching it is the user's call) would show it first. Nothing decided.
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

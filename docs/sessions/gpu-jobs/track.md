# gpu-jobs: what was made, what is in progress

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-28 | scripts/cluster for experiments' jobs (core hand-over section 11), the Explorer platform file, job specs (`--platform`, `--job`) | 8f0245b, 125cc4a, d21aaf7, 45b373e, 173c060, e70305a, b807f69, 1623873, 583068b | reviewed and re-verified by code-review |
| 2026-10-28 | matplotlib and its 6 dependencies in elm.lock.txt (code-review CL-1) | e06d8b8 (it also carried gen-select's staged renames by mistake) | reviewed; cluster env updated by job 11438588 (CPU, 1 min 48 s, COMPLETED; matplotlib 3.9.4 imports on c0591) |
| 2026-10-28 | gen-select Step 1's job spec | gen_select/jobs/sample_t07_p08_k20.job (17f4d18; earlier names 751db4c, 9387221) | sent to code-review; not submitted |
| 2026-10-28 | Explorer key login from the laptop (`ssh explorer`; RC's key in the cluster's ~/.ssh/authorized_keys) and the shared tmux session `gpu-jobs` | the laptop's ~/.ssh/config (backup config.bak-2026-10-28) | working |

## In progress
- gen-select Step 1 (sample_t07_p08_k20.yaml, 273,240 answers with per-token log p, about 7.6 H200 h): the user's yes
  for H200 on partition gpu (8 h x chain 3) stands; waits for code-review's OK on 08a1b77 (`sbatch --test-only`, 10-28: H200 start
  estimated 10-29 13:18, A100 80GB 14:47).

## Waits for the user
- .claude/rules/cluster.md still says "log in through the OOD shell, the user types the password": to be updated to
  `ssh explorer` through the add-rule skill.
- A passphrase on the RC private key (the user's choice).

## Notes for resubmission (2026-10-28)
- 11439657 (unsharded, snapshot a29f557) and the shards 11450141/42/43/46 (snapshot d509a34) predate gen-select's
  d41b5e4 (a row-schema check on write; rows unchanged, per gen-select). A resubmission from a newer snapshot resumes
  with `--accept-code-change "d41b5e4: row schema check on write, rows unchanged"` (typed out: a job spec cannot carry it).
- NCSA Delta: environment /projects/bjkt/hfeng6/envs/elm (= elm.lock.txt, checked), model hf_cache at 9216db57 (65.5 GB),
  clone /u/hfeng6/Enhancing_LLM_Memory with a write deploy key; no smoke test on Delta (user, 2026-10-28): the first
  real Delta job is the check. Next: trial jobs (arrays, afterok, the CPU partition), then platforms/delta.sh.

## State on 2026-11-12, 23:55 EST (HyperQueue in use)
- HyperQueue (hq v0.27.0, `~/bin/hq-v0.27.0/hq`, server in tmux `hq` on a login node, journal `~/hq/journal.bin`) holds
  gen-select's choose tasks; `submit.sh --hq` puts a job on its list (ff0722c, review fixes bd7ac2e; docs/cluster_explorer.md d).
  Queues: sharing-h200 (4), gpu-short-h200 (5), gpu-h200 (6), gpu-interactive-h200 (8), gpu-h200-b (9),
  gpu-interactive-h200-b (10), gpu-a100-b (11); all under account cs7980.202710.
- gen-select's 10% round: complete, 24 of 24 runs, on GitHub and Hugging Face. All-papers round (12 tasks, hq jobs 12,
  15-25): 3 tasks finished (t07 lists, t07 names30, t10 lists), 2 running on sharing, 7 waiting; 6 result commits wait in
  the cluster clone for `scripts/cluster/sync.sh` (each needs the user's yes; "以后自动同步" not answered).
- Partition gpu gives no card under cs7980.202710 (fairshare 0.14; estimate 11-13 17:27 EST). Decided by the user
  (11-12, through the coordinator): nothing changes now; when BiPO's code is ready and the user says so, the gpu queue
  moves to account cs5180.202710-staff (members: the user and yif.hu; never used): add a queue with
  `--account=cs5180.202710-staff`, then `hq alloc remove 6 --force` and `9 --force`. yif.hu stays unused.
- BiPO (the user's decision of 11-12, as the coordinator relayed it): the layer-24 rewritten full chain (train on build,
  then the tune generation with controls) gets the highest priority; layer 24 verbatim and layer 52 (both) queue after
  it. Its code is not reviewed yet; every submission still needs the user's yes here.
- Dashboard: https://claude.ai/artifact/E1XixZbNWVFF6MzERYY1DN, republished every 20 min by a session cron job from
  the scratchpad folder `dash/` (refresh.sh, refresh.py, page_template.html; a copy in the worktree's untracked
  `.dash_recover/backup/`, because a session restart empties the scratchpad). The older Dashboard-type artifact
  (84DuFsNf3fZ7mfPtSacBtF) is not updated any more.
- Leftovers to delete by hand with the user's OK: the snapshot folders of finished hq tasks in `~/elm_jobs/hq_*`.

## Recognition A/B (name selection), handed to gpu-jobs on 2026-12-17
Source: paper-tools (local_4a06bf08) and Codex, relayed by the user. gpu-jobs alone submits, places, watches, retries
and cancels every GPU job of it; paper-tools checks raw outputs and runs select and scoring (CPU). Design:
docs/discussions/codex/design/2026-12-16_name_selection_ab.md (section 4 the full scope, section 9 the shards).
- Qwen3-32B, both datasets, schemes A (binary) and B (comparative): smokes already submitted by paper-tools (Explorer
  sbatch 12677796 papers A, 12677798 papers B, 12677800 PopQA A, 12677802 PopQA B; --k 8 --limit 5; expected rows 197
  per paper job, 33 per PopQA job); never resubmit them. On paper-tools' "smoke OK", submit the full set without asking
  the user again: 12 runs (2 datasets x A/B x K = 8, 16, 32), entry points starts_choice/scripts/recognize/run.py and
  popqa/scripts/recognize/run.py, --exp recognize_<binary|comparative>_v1.yaml --model qwen3-32b --k <K> [--shard I/N].
  Report each full run's ref and shard count to paper-tools.
- Paper Author, six more models (qwen2.5-72b, llama-3.1-8b, llama-3.3-70b, mistral-small-3.2-24b, olmo-3.1-32b,
  qwen3-14b; config at a5d0ed44, pools checked by Codex): once paper-tools confirms no blocker, submit each model's A
  and B smoke (--k 8 --limit 5; expected rows 206, 75, 235, 177, 54, 145); paper-tools checks the raw rows; when a
  model passes, submit its A and B full runs for K = 8, 16, 32. A config or data mismatch goes back to paper-tools; never
  borrow another model's pool. 70B and 72B on AICR B200, the rest on Explorer H200.
- PopQA, the six other models: not ready (their upstream runs need Codex's code review first); wait for the notice.
- 2026-12-17 verdicts: scheme A smoke OK on both datasets (paper-tools, confirmed by Codex); PopQA B v1 not OK ("Answer:"
  echoes; v1 stays disabled); PopQA B is redone as a smoke with recognize_comparative_v2.yaml (main 087e442a), its
  full K = 8, 16, 32 only after paper-tools passes the v2 smoke; Paper B waits for paper-tools' own verdict.

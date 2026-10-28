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

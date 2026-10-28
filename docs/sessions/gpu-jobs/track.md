# gpu-jobs: what was made, what is in progress

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-28 | scripts/cluster for experiments' jobs (core hand-over section 11), the Explorer platform file, job specs (`--platform`, `--job`) | 8f0245b, 125cc4a, d21aaf7, 45b373e, 173c060, e70305a, b807f69, 1623873, 583068b | reviewed and re-verified by code-review |
| 2026-10-28 | matplotlib and its 6 dependencies in elm.lock.txt (code-review CL-1) | e06d8b8 (it also carried gen-select's staged renames by mistake) | reviewed; cluster env updated by job 11438588 (CPU, 1 min 48 s, COMPLETED; matplotlib 3.9.4 imports on c0591) |
| 2026-10-28 | gen-select Step 1's job spec | gen_select/jobs/sample_t07_qwen.job (751db4c) | sent to code-review; not submitted |
| 2026-10-28 | Explorer key login from the laptop (`ssh explorer`; RC's key in the cluster's ~/.ssh/authorized_keys) and the shared tmux session `gpu-jobs` | the laptop's ~/.ssh/config (backup config.bak-2026-10-28) | working |

## In progress
- gen-select Step 1 (sample_t07_qwen.yaml, 273,240 answers, about 7.6 H200 h): waits for code-review on 9b1ed96 and
  751db4c, then `sbatch --test-only` on gpu and gpu-short, then the user's choice and yes.

## Waits for the user
- .claude/rules/cluster.md still says "log in through the OOD shell, the user types the password": to be updated to
  `ssh explorer` through the add-rule skill.
- A passphrase on the RC private key (the user's choice).

# cluster-usage-research: what was made, what is in progress

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-22 | Jetstream2 checked (flavors, charges, quota, the allocation's state) | docs/cluster_jetstream2.md | done; numbers updated 10-26 |
| 2026-10-22 | docs/cluster.md renamed docs/cluster_explorer.md, every reference re-pointed | 5b8bcfc | done |
| 2026-10-22 | the session registry and its rule | SESSIONS.md, .claude/rules/working.md | done |
| 2026-10-24 | ACCESS GPU resources compared (Delta H200, Bridges-2, DeltaAI, Anvil AI, REPACSS, ACES) for our runs | this conversation only; a doc docs/cluster_access_options.md is proposed, not approved | open |
| 2026-10-26 | exchange of 800 ACCESS credits = 12 NCSA Delta GPU hours (about 4 H200 hours at charge factor 3) submitted by the user | ACCESS portal, CIS240885; approved 10-26 13:01 | done |

## Handed over: the NCSA Delta setup
From 2026-10-28 the Delta setup and runs belong to the gpu-jobs session (coordinator): env at
/projects/bjkt/hfeng6/envs/elm, repo clone, GitHub key done; the model download next. This session keeps the cluster
docs only. The notes below are the state this session found.

State 2026-10-27 (read from the user's mail and the ACCESS portal): NCSA login name hfeng6 (mail of 10-26 19:39,
"ready tomorrow"); NCSA Delta GPU active on CIS240885, 12 of 12 GPU hours, 4 users, ends 2027-07-29. Not yet known: the
Slurm account name (`<code>-delta-gpu`, from `accounts` after login); whether a -delta-cpu account exists.
Delta facts (docs, checked 10-27): SSH keys disabled for login (password + NCSA Duo every time); a job whose hours x SU
exceed the balance pends forever (QOSGrpBillingMinutes); H200 partition gpuH200x8, 48 h, factor 3.0; A100s are 40 GB.
1. The user adds hfeng6 as a user of NCSA Delta GPU (ACCESS portal, CIS240885, Users + Roles).
2. NCSA finishes the setup (a few days); the NCSA username appears in the ACCESS profile ("Resource Provider Site
   Usernames"); password at identity.ncsa.illinois.edu; NCSA Duo at duo.security.ncsa.illinois.edu.
3. Login login.delta.ncsa.illinois.edu; environment (elm.lock.txt), the model into /projects; batch jobs only on
   gpuH200x8 (interactive costs 6x); a smoke test and a speed test of at most 1 hour.
4. Check: login delay, network from compute nodes (Hugging Face, GitHub), job arrays or dependencies, seconds per
   answer against Explorer's 0.10 s, real queue waits.

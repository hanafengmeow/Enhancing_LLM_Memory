# cluster-usage-research: what was made, what is in progress

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-22 | Jetstream2 checked (flavors, charges, quota, the allocation's state) | docs/cluster_jetstream2.md | done; numbers updated 10-26 |
| 2026-10-22 | docs/cluster.md renamed docs/cluster_explorer.md, every reference re-pointed | 5b8bcfc | done |
| 2026-10-22 | the session registry and its rule | SESSIONS.md, .claude/rules/working.md | done |
| 2026-10-24 | ACCESS GPU resources compared (Delta H200, Bridges-2, DeltaAI, Anvil AI, REPACSS, ACES) for our runs | this conversation only; a doc docs/cluster_access_options.md is proposed, not approved | open |
| 2026-10-26 | exchange of 800 ACCESS credits = 12 NCSA Delta GPU hours (about 4 H200 hours at charge factor 3) submitted by the user | ACCESS portal, CIS240885; approved 10-26 13:01 | done |

## In progress: the NCSA Delta trial
1. The user adds hfeng6 as a user of NCSA Delta GPU (ACCESS portal, CIS240885, Users + Roles).
2. NCSA finishes the setup (a few days); the NCSA username appears in the ACCESS profile ("Resource Provider Site
   Usernames"); password at identity.ncsa.illinois.edu; NCSA Duo at duo.security.ncsa.illinois.edu.
3. Login login.delta.ncsa.illinois.edu; environment (elm.lock.txt), the model into /projects; batch jobs only on
   gpuH200x8 (interactive costs 6x); a smoke test and a speed test of at most 1 hour.
4. Check: login delay, network from compute nodes (Hugging Face, GitHub), job arrays or dependencies, seconds per
   answer against Explorer's 0.10 s, real queue waits.

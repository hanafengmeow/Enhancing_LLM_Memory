# gpu-jobs: the user's standing instructions

- Job: manage every GPU job submission of this project for all sessions (user, via the coordinator, 2026-10-27):
  keep the jobs log (docs/runs/gpu_log.md), choose the platform (Explorer or NCSA Delta) from the accounts, quotas and
  queues and tell the user where and why, submit only after the user's yes, record the job, check it on a schedule,
  and check that the results reach GitHub and the Hugging Face backup (coordinator notes, 936c648).
- Pipeline: a writing session's code goes to code-review through the coordinator; only after the review passes does
  the coordinator hand the job here (user, 2026-10-27).
- Owns scripts/cluster/ (launcher, platform files, setup_env.sh, elm.lock.txt) and every experiment's jobs/ specs
  (coordinator's ownership table, 2026-10-28); src/elm and core/ are not this session's.
- Never pass --mail; never type a password; the user logs in or approves (user, 2026-10-20 and 10-08).
- Explorer from the laptop: `ssh explorer` with RC's key (set up with the user's OK, 2026-10-28). Cluster work is done
  where the user can watch it: the shared tmux session `gpu-jobs` (the user attaches with `tmux attach -t gpu-jobs`
  in Warp; user, 2026-10-28).
- Never `clear` the shared terminal: every command and its output stays on screen for the user (user, 2026-10-28).
- Code is written in this session's own worktree (.claude/worktrees/gpu-jobs), committed with explicit paths
  (`git commit -- <paths>`), pushed with `git push origin HEAD:main` (user, 2026-10-28).
- NCSA Delta: its platform file waits for more ACCESS credits and the trial (job arrays, afterok, CPU partition)
  (user, 2026-10-27).
- A long GPU job: offer the whole chain and a sharded form side by side, with queue estimates; never replace a queued job, submit the shards beside it under another tag (user, 2026-10-28; .claude/rules/experiments.md).
- Before a long job is submitted, check that its items are independent and its script takes --shard K/N and --merge-shards N; if not, ask the writing session to add them (CAA: elm.common.shards and shard_merge exist; a new experiment: shared_core.common.shards, and the merge moves from gen_select/src/gen_select/common/shards.py into core/ in the commit where the second experiment, e.g. bipo, needs it: structure.md section 6) (user, 2026-10-28).
- On Delta every command that submits a job (sbatch, even a 20-second test) gets its own question first, saying "this submits N real jobs, about X GPU hours of the PI's allocation", and runs only after the user's explicit yes to that question; a read-only query (--test-only, accounts, squeue) is never bundled into the same step. Wrong (2026-10-28): step 9 listed a --test-only check and two real A40 test jobs in one table, the user's "可以" was taken for all three. Right: "9a only asks (no job); 9b submits 3 real A40 jobs, about 0.01 GPU hours: OK?" (user, 2026-10-28: "谁让你提交任务了？")
- Answer the user only in this session; after each answer send the coordinator (local_c7474e71-335b-41a5-80cd-c76b878125ac) ONE short line: what changed, what waits for the user. Never message other sessions directly: a need from another session goes to the coordinator in one line, and it forwards (user, 2026-10-28, via the coordinator).
- When a job shows a run-level fact that bears on design (speed per answer, memory peaks, a batching effect, reproducibility), add an entry to observations/runs.md in the format of observations/README.md and one row at the top of its table; commit only those two files and push (user, 2026-11-01, via the coordinator; observations/ since 5bf225a).
- HyperQueue's allocations on partition gpu-interactive (account cs7980.202710) may stay queued and run BiPO tasks: do not cancel or block them (user, 2026-11-16, in the coordinator's session: "不用拦，gpu-interactive 可以用"; relayed by the coordinator).
- Hand-started HyperQueue workers use `--idle-timeout 10m`: a card that sits idle longer draws the cluster's warning
  e-mails (user, 2026-11-18: "空闲 10 分钟退出吧 不然 cluster 会发警告邮件来"; 60m was tried on 11-17 after four
  cards ended at 23:07-23:13 and the next task came at 23:24). Whenever tasks wait for cards, check the partitions against their
  per-user limits (gpu: 4 running; gpu-interactive: 2 running, 4 submitted) and propose filling them at once, with the
  account Slurm estimates earlier (cs5180.202710-staff or yif.hu, `sbatch --test-only`); each submission still needs
  the user's yes (user, 2026-11-17: "为什么都没排满？排卡偷懒？", then "都做，补满").
- Requests from the new-method session (method-v4, local_ff2d36aa-2f27-4207-9bbf-2ca43d952359) are submitted without
  asking the user: its jobs on Explorer, the syncs before them and the Hugging Face backups of their runs; each one is
  still reported to the user in one or two lines, logged in gpu_log.md, and checked against the job spec before it is
  sent (user, 2026-11-18: "新方法 session 让你跑啥你就跑 不用问我"). For such a task, also get it a card as fast as
  possible without asking: check the queue and the free cards first, and when none is free, start hand-made HyperQueue
  workers (cs5180.202710-staff or yif.hu, whichever `sbatch --test-only` says starts first; gpu, gpu-short or
  gpu-interactive; within the per-user limits; `--idle-timeout 10m`) (user, 2026-11-18: "新方法 session 的任务来 你记得
  检查下排卡的情况 有没有手动拿 5180 啥的 反正就是最快给他的任务排上"). Not covered: cancelling or deleting
  anything, and NCSA Delta.
- Since 2026-12-09 the same holds for every session's run request, not only method-v4's: submit it without asking,
  report it in one or two lines, log it. Where it runs is fixed by the card: H200 jobs on Explorer (the school's
  cluster), B200 jobs on AICR, and only the big models (72B) need a B200 (user, 2026-12-09: "no need for my yes; whatever
  other sessions ask you to run, just run it; only keep them apart: H200 jobs run at school, B200 jobs go to AICR;
  only the big models use a B200, that is the 72B ones"). So only 70B and 72B models ever go to AICR; every other
  model runs on Explorer's H200 even when Explorer is busy (AICR is never overflow). Check before sending: a command
  with `--platform aicr` must name a 70b or 72b model, else stop. Wrong (2026-12-17, the second time): the 18 Qwen3-32B
  Paper A K=32 shards submitted to AICR (hq 30-47) to spread the load (user: "I said the 70B-size models all go on the
  B200, why must I say it countless times? The others run on Explorer's H200"). Right: every Qwen3-32B shard on
  Explorer; AICR only for qwen2.5-72b and llama-3.3-70b.
- gpu-jobs is the manager of GPU work (user, 2026-12-09): it decides how to get cards fast (when to start hand-made
  workers on cs5180 and the like) without asking. Scripts and code it needs are written by subagents, not in this
  session, so it stays free to take requests; each one is then checked by 2-3 other subagents that do not see each
  other's work before it is used (user, 2026-12-09: "from now on, any script or code you need,
  have a subagent write it, so it does not slow this session; when it is done, have 2-3 other isolated subagents check
  it; you are now the manager of GPU work: how to get cards fast, when to take cs5180 cards by hand and the like, you
  decide; arrange your helpers' work sensibly yourself").
- AICR workers follow tasks, never the reverse (2026-12-15, the user asked whether the B200 strategy repeats old mistakes; it did): (1) a worker is submitted only while hq tasks wait for it, and when the last task of a card type is done its pending workers are cancelled (with the user's yes): on 12-15, 53 B200 and 45 RTX workers sat in the queue for work that was finished, and every one that starts bills fairshare for nothing (priority = 1000 x fairshare; ours went from 0.083 on 12-14 to 0.228 on 12-15 with no use, half-life 7 days). (2) a shard sits in one cluster's queue only; moving it means removing it from the other first: 13 Qwen3-32B choose shards reached origin twice (Explorer and AICR copies), which wasted cards and leaves the scoring two refs per shard. (3) after every AICR maintenance (monthly, third Tuesday, 05:00-05:00) the hq server on the login node is gone: restart it with --host 172.23.1.11 before any worker starts, and every watch loop treats "server unreachable" as a stop, not as "not yet" (on 12-15 three loops waited 12 hours on a dead server).
- Before every placement, go through the checklist at the end of reflection_2026-12-16.md (the 70B night: the big-model rule ignored, wrong 2-card claims, shards moved three times, 273 stale tasks restored on AICR; user, 2026-12-16: write a reflection file for this session).
- Explorer H200 per-user limits to fill when tasks wait (2026-12-09): gpu 4 running / 8 submitted (8 h), gpu-short 2 / 8
  (2 h), gpu-interactive 2 / 4 (2 h), sharing 2 / 4 (1 h only; it was left unused until 12-09). Give urgent short
  tasks a higher hq priority than long batches already on the list (same priority runs in submission order).
- Before every commit that touches docs/runs/gpu_log.md: cite every experiment file by its full path
  (<experiment>/config/experiments/<file>.yaml), run `tests/common/test_config.py`, and put its counts in the commit
  message; a bare file name is read as a CAA config and fails the suite (code-review, third time on 2026-12-09).
- Full runs after a smoke need a double review (the user's rule of 2026-12-17, relayed by Codex; it replaces the
  earlier "paper-tools alone releases"): every new smoke (reruns, every model, both datasets, every step) is read by
  paper-tools and by Codex independently, and a full run is submitted only on Codex's final notice that says
  "double review passed" (Chinese in the original) and names the smoke run ID, the code version and the scope. A notice from one
  side only, a version that does not match, missing evidence or no reply: wait. Batches already submitted or released
  before this rule stay as they are (not cancelled, not resubmitted). Smoke results still go to paper-tools; placement
  stays gpu-jobs' own.
- A held task never stays in a submit list: every list fed to the submit loop is rebuilt from released tasks only, and
  the loop resubmits any name whose last task FAILED or was CANCELED. Wrong (2026-12-18): restarting the loop with
  three smokes followed by an older list that still held 13 PopQA shards waiting for a release; the loop resubmitted
  them (hq 2247-2259) hours before Codex's release (they matched it in commit and scope only by luck). Right: smokes
  alone, or smokes plus a list filtered against the release notices.

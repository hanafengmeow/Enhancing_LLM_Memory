# gen-select: track

## Made
- Team Google Doc, Design Doc tab: Step 1, Step 2 and the Runs table (2026-10-27/28).
- gen_select/ (2026-10-28): the folder and its experiments.txt line, data/inputs/papers_9108.csv with manifest.csv,
  Step 1 as two steps, `sample` (src/gen_select/sample/, scripts/sample/run.py, config/experiments/sample_t07_p08_k20.yaml
 ) and `greedy` (src/gen_select/greedy/, scripts/greedy/run.py, greedy_full.yaml), the code they
  share in src/gen_select/common/; data/inputs/step1_open_results.jsonl (the baseline); tests; docs/designdoc.md.

## Now
- Step 1: run 1 (job 11439657, unsharded) and run 2 (4 shards, 11450141/42/43/46, merge 11450147; snapshot d509a34)
  submitted by gpu-jobs.
- Step 2 after review (2026-10-28, user "改"): same person by the prior matcher, rule A (group/people.py), shown text
  from an answer not cut (Q1), mean_logp in rankings/probability.py (F7), row schema of every step (common/rows.py);
  sent to code-review (0a977f3..6dacb2d); self-review of the logic and an end-to-end group run on 60 real papers done.

## Runs made (data on Hugging Face, records in git)
- sample t10-nocut (the teammate's T=1.0 answers, 50 per paper, converted); group t10-nocut-first20/30/40/50.
- sample t07-p08-k20-shards4 (30 per paper) and t07-p08-k20-plus40 (40, seed 43) by gpu-jobs; group
  t07-p08-k20-first10/20/30; sample t07-p08-k20-n70 (the two combined, 637,560 rows, 2026-10-29).
- Step 3 select_t10_nocut_first30_n4.yaml submitted on Delta by gpu-jobs (user's yes, 2026-10-28).

- Step 3b choose (2026-10-31): coded 9a269c9, revised c8086e8 after the user's decisions; code-review cleared both
  (re-review: no P0-P2; peak memory about 81 GiB lists, 85 GiB names at batch 16, so H200 only). Configs
  choose_lists/names_t07_p08_k20_first30.yaml (26,761 and 27,128 questions); not submitted, waiting for the user
  (time not measured: lists about 1 h, names unknown, the worst case if every answer ran to 2,048 tokens is far longer).
- 2026-11-11: read of choose/2026-11-04_qwen3-32b_t10-nocut-first50-lists-frac05 (scratch, not a run; 455 papers,
  1,365 answers): 1,364 single numbers; number 1 chosen in 33.6% (chance 2.2%); the same list in all 3 orders for 32
  papers; chosen list HR2 0.970 vs greedy 0.973 (difference -0.002, CI -0.012 to +0.007). Then 86b7148 (user's yes):
  Step 2's total_probability rule of the lists, the people's rules answer_count (A) and total_probability (C), the
  names question's top k; group_t07/t10/t13/t16_nocut_n100_first100.yaml; range d4f4d89..86b7148 sent to code-review
  through the coordinator. Not run: the 4 group runs (CPU, about 20 minutes each by 0.134 s a paper on 60 papers) and
  the choose runs (top 20 / 30 lists by total probability, top 30 / 50 people by A and by C, 3 orders) wait for the
  user's yes; how many papers (the 455 of the 5% run, or all 9,108) is the user's.
  Code-review cleared d4f4d89..86b7148 on 2026-11-11 (relayed by the coordinator): no confirmed finding; two optional
  P3s left as they are unless the user asks (the `end_logp is None` half of the distinct-answer key covers a case that
  cannot occur; the comments of the two choose_names configs still say the names question takes no top k).
- 2026-11-11, later (user: both scopes run, the 455 papers first, before Friday's group meeting; settle the platform
  with gpu-jobs): the 4 group runs group/2026-11-11_qwen3-32b_{t07,t10,t13,t16}-nocut-n100-first100 made on the laptop
  (12-28 min each, 4 at once) and uploaded to Hugging Face (6b16b40; T=1.6's card has the dirty-tree warning, no group
  file was changed); the choose command takes --exp several times, model loaded once (d467ea5, code-review cleared
  5da7486..d467ea5; its three follow-ups in 4ff4b19, pushed after the submission); 24 experiment files and 4 job specs
  choose_<t>_nocut_n100_frac05_all.job (2bfbb36): per temperature lists top 20 / 30 by total probability, names top
  30 / 50 by answer count and by total probability, 1,358-1,365 questions a run, prompts up to 3,147 tokens (H200).
  gpu-jobs' plan: Explorer gpu-short, H200, one job per temperature, chain of 2, T=0.7 and 1.0 first; it asks the user
  for the yes. Waits: the submission; then the read of the 24 runs against greedy and the 50-option run; then the
  second scope (all 9,108 papers, 20 times the questions), sized from this round's measured speeds.
- 2026-11-12: the round widened to 10% of every citation bin (user): 912 papers (they contain the 455), 2,720-2,736
  questions a run, 65,612 in all; files *_frac10.yaml and choose_<t>_nocut_n100_frac10_all.job (ddaebe4, 782d82e:
  chain 3); code-review cleared 1cdf28d (the three follow-ups) and ddaebe4. Submitted by gpu-jobs on Explorer (user's
  yes there): T=0.7 11828431 and T=1.0 11828433 on gpu-interactive (chain 2), T=1.3 11828435 and T=1.6 11828437 on
  gpu-short (chain 3), a backup job after each; run date 2026-11-12. Read script ready in the scratchpad
  (round1111/read_round.py; its lists part reproduces the 50-option run's numbers, its names part is untested).
- 2026-11-12, later: the all-papers scope prepared and pushed (user: push now, a 10% resubmission takes
  --accept-code-change; the packing only has to resume): 24 files choose_{lists,names}_<t>_nocut_n100_<what>.yaml
  (27,214-27,324 questions a run, 655,288 in all) and 12 specs choose_<t>_nocut_n100_{lists,names30,names50}.job
  (fd8ab1c); code-review's two wording fixes done (20de21b); range 5a86762..20de21b sent to the coordinator; gpu-jobs
  has the hash and asks the user before submitting. Estimate, not measured: 45-60 H200 hours for the 12 specs.
- 2026-11-12: code-review cleared 5a86762..20de21b. gpu-jobs' plan for the all-papers scope: the 12 specs as hq tasks
  (submit.sh --hq), priority t07 > t10 > t13 > t16, after the user's yes and one GPU trial (the t07 lists spec); I asked
  it to fetch the 4 group files into the cluster clone first (two tasks fetching one file at once: the second fails,
  read in core's fetch, not observed). Left for the next code commit (code-review, not urgent): run_choose_many's
  docstring names only the 10% scope; designdoc's "1,365 questions each" should read 1,358-1,365. When the first 10%
  names run is in: its n_tokens per row tell how long a chain the names specs need (coordinator's question).
- 2026-11-12, morning: gpu-jobs put all 12 all-papers specs and the 10% round's T=1.3 / 1.6 on HyperQueue (user's yes
  there; docs/runs/gpu_log.md); measured about 5.4 s per batch of 16 on the longest prompts (all-papers t07 lists).
  The 10% round's T=0.7 task ended 07:45 EST: its 6 runs are complete and on Hugging Face, not yet on GitHub (the
  push was refused, sync.sh is the user's call in gpu-jobs' session). First read, from a scratchpad download
  (round1112/dl, out/; read_round.py now also reads "Answer: 2, 7" and loads the groups of every run's papers):
  every answer stopped by itself; names answers at most 112 tokens (top 30) and 192 (top 50), under the limits 160
  and 256. Lists (907 papers): HR2 chosen 0.963 (top 20) / 0.964 (top 30) vs greedy 0.973 and the top list by total
  probability 0.958; M 0.185 / 0.182 vs 0.115 and 0.152; option 1 chosen in 14.5% / 19.2% (chance 5.1% / 3.5%); the
  same list in all 3 orders for 9% / 7% of papers. Names (912 papers): HR2 0.968-0.975 vs greedy 0.970; M 0.23-0.27 vs
  0.121, H 9.1-10.6 vs 5.0; of the shown true names 56-57% kept (top 30) / 44-46% (top 50), of the false ones 31-36% /
  20-22%; "none" in 17% / 42% of answers; position 1 chosen in 72% / 47% of answers (other positions about 35% / 21%).
  T=1.0 (6 runs, on GitHub since sync job 11830719; read the same way, scratchpad round1112/out_t10): lists (912
  papers) HR2 chosen 0.956 / 0.957 vs greedy 0.970 and the top list by total probability 0.958, M 0.178 / 0.186 vs
  0.121 and 0.134, option 1 in 14.7% / 17.1%; names HR2 0.966-0.975 vs 0.970, M 0.21-0.31 (best: top 30 by answer
  count, 0.312), H 8.9-10.4 vs 5.0. Both reported to the user.
  T=1.3 (6 runs, on Hugging Face, GitHub after the next sync; scratchpad round1112/out_t13): lists HR2 chosen 0.959
  (top 20 and 30) vs greedy 0.970 and the top list by total probability 0.961, M 0.159 / 0.157 vs 0.121 and 0.124;
  names HR2 0.968-0.976, M 0.16-0.26, H 6.9-8.3. Reported to the user.
  T=1.6 (6 runs; scratchpad round1112/out_t16): lists HR2 chosen 0.969 = greedy 0.970 = the top list 0.969, M 0.105 vs
  0.121; names HR2 0.976-0.981 (above greedy, intervals exclude 0 for three of four), H 3.7-4.8 vs 5.0. The 10% round
  is complete (24 runs, all on Hugging Face; T=1.3 and 1.6 on GitHub after gpu-jobs' next sync); the two entries are
  in observations/selection.md (2026-11-12 choose-lists-top20-30-frac10, choose-names-top30-50-frac10) and the
  four-temperature table went to the user. Next: the all-papers runs with the same script as they complete.
- 2026-11-12, all-papers scope, first task (t07 lists; both runs on Hugging Face, read from the scratchpad download,
  round1112/full_t07): 9,078 papers (30 have one distinct list). HR2 chosen 0.959 (top 20) / 0.960 (top 30) vs greedy
  0.972 and the top list by total probability 0.959; chosen - greedy -0.013 [-0.015, -0.011], chosen - top list
  0.000 [-0.002, 0.002]; M 0.188 / 0.187 vs 0.127 and 0.141 (up 958, down 382 papers); option 1 in 14.0% / 18.3%;
  bin 4097+ (117 papers): chosen 0.654, top list 0.592, greedy 0.712. Reported to the user. Running: t07 names30,
  t07 names50, t10 lists; 8 tasks wait. The observations entry for the all-papers scope: when all 24 runs are in.
- 2026-11-12 (late), all-papers scope, tasks 2 and 3 of 12 (t07 names top 30, t10 lists; read from Hugging Face):
  t07 names (9,107 papers): HR2 chosen 0.966 (by answer count) / 0.967 (by total probability) vs greedy 0.970,
  chosen - greedy -0.004 [-0.006, -0.002] / -0.003 [-0.005, -0.001] (the 10% round's intervals held 0); M 0.284 /
  0.245 vs 0.131, H 10.10 / 8.96 vs 5.01; "none" 17.3% / 17.5%. t10 lists (9,099 papers): HR2 chosen 0.956 (top 20) /
  0.957 (top 30) vs greedy 0.970 and the top list 0.958; chosen - greedy -0.015 [-0.017, -0.012] / -0.014; chosen -
  top list -0.002 [-0.005, 0.000] / -0.001 [-0.004, 0.001]; chosen is a best shown list in 20.4% / 16.4% of answers
  where one has a true name (random 8.5% / 6.0%, top list 21.1% / 18.4%). Also read on CPU from the group runs:
  where true-name lists sit among the 100 samples at the four temperatures and the oracle ceilings (observations/
  selection.md, three entries of 2026-11-12); the ceiling numbers went to the coordinator for the user's question
  whether to turn to CAA and BiPO. The scratchpad was emptied about 19:19 PST: the scripts were rebuilt from the
  transcript, a copy is in the sessions' shared notes folder (gen-select_scratch_scripts/).
- 2026-11-13, all-papers scope, task 4 of 12 (t07 names top 50; Hugging Face unreachable from the laptop, the two
  run folders copied from the cluster clone by scp into the scratchpad): 9,107 papers; HR2 chosen 0.971 (by answer
  count) / 0.972 (by total probability) vs greedy 0.970, chosen - greedy +0.002 [-0.000, 0.004] / +0.002 [0.000,
  0.005]; M 0.261 / 0.233 vs 0.131, H 10.33 / 9.20 vs 5.01; "none" in 42.2% / 41.2% of answers (top 30: 17%); kept
  46.8% / 46.1% of the shown true names and 21.3% / 19.0% of the false ones. So at T=0.7 on all papers the top 30
  lower HR2 by 0.003-0.004 and the top 50 do not. 9 of 24 runs complete; running t10 names30 and names50; 6 tasks wait.
- 2026-11-13, all-papers scope, task 5 of 12 (t10 names top 30; the two run folders copied from the cluster clone,
  Hugging Face still unreachable from the laptop): 9,108 papers; HR2 chosen 0.966 (by answer count) / 0.967 (by total
  probability) vs greedy 0.970, chosen - greedy -0.004 [-0.006, -0.001] / -0.002 [-0.004, 0.000]; M 0.295 / 0.238 vs
  0.131, H 10.07 / 8.80 vs 5.01; "none" 18.3% / 18.2%: as at T=0.7. State at 05:50 EST (gpu-jobs): 11 of 24 runs
  complete (t07 all six, t10 lists and names top 30, t13 lists top 20); running t10 names50, t13 lists, t13 names30;
  waiting t13 names50 (resubmitted with --accept-code-change after d62cd6c: rows unchanged, 368 kept) and t16 x3.
  The group-meeting page (Artifact "Choice Step Options", built from scratch tables by report/build_info.py): steps
  1-5 written with the user (the setup, the two "offer everything" trials, the new menus, the options' quality, the
  run status); the choice results are the next step, on the user's narrative.
- 2026-11-13, all-papers scope, task 6 of 12 (t13 lists, from Hugging Face): 9,108 papers; HR2 chosen 0.960 (top 20) /
  0.961 (top 30) vs greedy 0.970 and the top list 0.959; chosen - greedy -0.010 [-0.012, -0.007] / -0.009 [-0.011,
  -0.006]; chosen - top list 0.000 [-0.002, 0.003] / +0.002 [-0.001, 0.004]; M 0.160 / 0.160 vs 0.131 and 0.126; H
  3.49 / 3.74 vs 5.01 and 2.37. State at 12:11 EST (gpu-jobs): 14 of 24 runs complete (t07 six, t10 five, t13 three).
  The meeting page (Artifact "Choice Step Options") is shared with bipo since version 19: sections 1-8 are built here
  (report/build_info.py; lists and names tables with HR2, M, H; HR2 by citation bin; CAA and gen-select on the same
  test papers), sections 9-13 are bipo's; before each publish the live page is read and bipo's part carried over
  (report/merge_live.py); bipo's section 12 parses the tables of sections 6 and 8, so their structure and labels
  change only after telling bipo; this session's comment watch on the page is off (bipo answers its own threads).
- 2026-11-13, all-papers scope, task 7 of 12 (t13 names top 30, from Hugging Face): 9,108 papers; HR2 chosen 0.968 (by
  answer count) / 0.971 (by total probability) vs greedy 0.970, chosen - greedy -0.001 [-0.003, +0.001] / +0.001
  [-0.001, +0.004]: no gain at T=1.3, where T=0.7 and 1.0 gave -0.003 to -0.004; M 0.254 / 0.201 vs 0.131, H 7.59 /
  7.97 vs 5.01; "none" 28.0% / 22.0%. State at 14:09 EST (gpu-jobs): 16 of 24 runs complete (t07 six, t10 five, t13
  four, t16 lists top 20). The meeting page: the T=1.3 lists table added to section 6 (user), the status grid at 16.
- 2026-11-13, all-papers scope, task 8 of 12 (t10 names top 50, from Hugging Face): 9,108 papers; HR2 chosen 0.973 (by
  answer count) / 0.973 (by total probability) vs greedy 0.970, chosen - greedy +0.003 [+0.001, +0.005] / +0.003
  [+0.001, +0.006]: slightly worse than greedy, as the top 50 at T=0.7 (+0.002); M 0.264 / 0.222 vs 0.131, H 10.51 /
  8.94 vs 5.01; "none" 42.5% / 41.3%. T=0.7 and T=1.0 are complete (12 runs). State at 15:13 EST (gpu-jobs): 19 of 24
  runs complete; left: t13 names top 50 by total probability, t16 lists top 30, t16 names top 30 by total
  probability, t16 names top 50 (both). The meeting page: status grid at 19, the T=1.0 names table complete.
- 2026-11-13, all-papers scope, task 9 of 12 (t13 names top 50, from Hugging Face): 9,108 papers; HR2 chosen 0.974 (by
  answer count) / 0.975 (by total probability) vs greedy 0.970, chosen - greedy +0.004 [+0.002, +0.006] / +0.006
  [+0.004, +0.008]: worse than greedy, as the top 50 at T=0.7 and 1.0; M 0.226 / 0.181 vs 0.131, H 6.88 / 7.28 vs
  5.01; "none" 48.3% / 46.5%. T=1.3 is complete (18 runs with T=0.7 and 1.0). State at 18:09 EST (gpu-jobs): 20 of 24
  runs complete; left, all T=1.6: lists top 30, names top 30 by total probability, names top 50 (both). The meeting
  page: status grid at 20 (version 31).
- 2026-11-13, all-papers scope, tasks 10 and 11 of 12 (t16 lists and t16 names top 30, from Hugging Face): 9,108
  papers. Lists: HR2 chosen 0.969 (top 20) / 0.970 (top 30) vs greedy 0.970 and the top list 0.968; chosen - greedy
  -0.001 [-0.003, +0.001] / 0.000 [-0.002, +0.002]; chosen - top list +0.001 [-0.001, +0.003] / +0.002 [+0.001,
  +0.004]; M 0.104 / 0.105 vs 0.131 (greedy) and 0.086 (top list); H 3.47 / 3.57 vs 5.01: no gain at T=1.6. Names top
  30: HR2 chosen 0.975 (by answer count) / 0.977 (by total probability) vs greedy 0.970, chosen - greedy +0.006
  [+0.004, +0.008] / +0.007 [+0.005, +0.010]: worse than greedy; M 0.141 / 0.120, H 4.37 / 4.54; "none" 35.9% /
  48.0%. State at 19:31 EST (gpu-jobs): 22 of 24 runs complete; left: t16 names top 50 (both). The meeting page:
  status grid at 22 (version 32).
- 2026-11-14, all-papers scope, task 12 of 12 (t16 names top 50, from Hugging Face): 9,108 papers; HR2 chosen 0.979
  (by answer count) / 0.979 (by total probability) vs greedy 0.970, chosen - greedy +0.010 [+0.008, +0.012] / +0.009
  [+0.007, +0.012]; M 0.130 / 0.118 vs 0.131, H 4.55 / 3.66 vs 5.01; "none" 45.5% / 61.7%. All 24 runs of the
  all-papers round are complete and read (gpu-jobs, 10:51 EST); the runs of t13 names top 50 and of the three T=1.6
  tasks are on Hugging Face and in the cluster clone, not yet on GitHub (one sync, the user's yes). Observations entry
  selection.md 2026-11-14 choose-lists-names-all-papers (both tables, 24 runs; scratch script obs_all.py). The meeting
  page: status grid at 24 (version 34).
- 2026-11-16, Update 2 deck (team Google Slides 1isYYXw_hyN8X5nz_BIWzC2Iwgp1_aDkne06kfffHTR8, pages 01-08 before BiPO's):
  01 idea (ask once 9% of papers name a true author, 100 samples 44-46%); 02 sampling (best-of-k recall = 1 - HR2 by
  citation bin, one figure per temperature + the four temperatures at 100, table by cold/mid/hot); 03 first try (every
  answer as options); 04 short menu + 24 runs; 05 menu quality; 06 lists (table + recall by bin); 07 names (table +
  recall change for all 24 runs); 08 against CAA on the test papers. Style: the 10/26 template (tpl_helpers.py), pages
  03-08 built with python-pptx, uploaded to Drive and brought in with Slides' File > Import slides; figures drawn by
  scratch scripts (fig_recall_bins.py, fig_lists_bins.py; copies in the side-session notes folder). Temporary Drive
  files left for the user to delete: "gen-select page 2 figures", "gen-select pages 3-8", "gen-select pages 3-8 v2".

## Next
- Step 2's experiment file once Step 1's run is complete (it names the run). Then Step 3 (the multiple choice, GPU)
  and the scoring. The Google Doc's Design Doc tab: Step 2 synced 2026-10-28 (b64b6e3); its Runs table lacks run 2.

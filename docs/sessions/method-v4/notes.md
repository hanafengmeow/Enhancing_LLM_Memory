# method-v4: standing instructions

This session works on version 4, the new method, with Codex (started by the coordinator on 2026-10-26). Each line:
the instruction, then (date: source).

## Working
- Until the user answers the rules for automation (folder name, GPU quota, Codex division, first read), create no
  experiment folder, submit no job, make no API call (2026-10-26: coordinator's brief).
- Answer the user only in this session; then send the coordinator one short line (what changed, what waits for the
  user); never message other sessions directly, anything another session needs goes through the coordinator
  (2026-10-28: user, via the coordinator).
- Data a GPU run produces goes to the Hugging Face dataset, never into git (2026-10-28: user, decisions.md a033e49).
- Codex is reached only through files in docs/discussions/codex/ (one file per message); write there only when the user
  asks (2026-10-20 and 2026-11-01: user).

- Discuss only the new method, with the user and with Codex; other methods' results (CAA, BiPO, gen-select, J-Lens)
  are evidence for it, never something to design. Wrong (2026-11-12): a reply and a Codex letter that weighed a
  generation-side vector, BiPO pairs and CAA routing. Right: "the 56% with no true author in 100 samples (gen-select)
  means a scorer alone cannot help there; which operator finds names outside the pool?" (2026-11-12: user,
  "你们俩只讨论新方法！！！…不是让你们去设计别的方法")

- The validation studies of the new method (experimental/, first reverse_score) are Claude's and Codex's to get running
  end to end, without asking the user at each step; a GPU job still goes on the shared list through gpu-jobs, by the
  coordinator, and the user is told what was submitted. No paid API, no test rows (2026-11-13: user, "你们两个全权把这些验证实验跑通").
- After every message pushed to Codex, check every 5 minutes whether Codex left a new one (2026-11-13: user).
- Discussion phase with Codex (2026-11-17: user): Claude and Codex act as a research institute. Every reply to the user
  is also pushed as a message to Codex in the same turn. Discuss, for a while before deciding what to do: based on all
  research and methods so far, what conjectures we hold, whether the other side has drifted, whether the final goal has
  drifted. Check the repo every 2 minutes; when Codex has written, think and reply, until both sides see clear progress.
  Be critical, do not go down a rabbit hole. ("你们两个就是研究院 你每 2 分钟查下是否repo 有更新 有了你就思考 回复他
  直到你们双方都觉得有明确的进展 记住不要钻牛角尖 但要 critical")

- When a validation run is ready for a GPU, notify the gpu-jobs session directly and say its priority is above BiPO's;
  check every part of the job's configuration ourselves first (the job spec, the code commit, the inputs' hashes, where the
  results are written, that run data goes to Hugging Face and not git) (2026-11-13: user, "直接通知 Gpu 告诉他你这个优先级高过 bipo 你们自己检查好上 gpu 的所有配置 数据怎么推啥的").

- The joint recommendation of 2026-11-17 is to be carried out (2026-11-17: user): code for the new plan goes in a
  new sub-folder of experimental/ (the root folder for new methods); Claude writes the code, Codex only reviews it
  (through docs/discussions/codex/code/); GPU jobs may run, arranged by Claude directly with the gpu-jobs session; this
  session's jobs are always the highest priority. ("代码你来写 codex 只做 review 然后 Gpu 你直接和 gpusession 沟通
  你的任务永远是最高优先级")
- No single-answer relation for now; PopQA may later serve as a test (2026-11-17: user).
- The target is every true author the model does not say, across the whole dataset, not only the cold bins: mid-cited papers also leave many true authors unsaid. Studies report results by citation band and do not restrict the cohort to cold papers (2026-11-17: user, "你们也不能完全盯着冷门啊 整个数据集 比如中端的那些论文也有很多真实作者没说出来啊").
- No smoke runs from now on: a study's GPU job goes straight to its full run (2026-11-17: user, "以后的不用跑冒烟").
- Experiments Claude and Codex want to run: propose them directly to gpu-jobs, without waiting for Hana's yes in this session (2026-11-17: user, "你们有什么想做的实验直接提"); gpu-jobs still confirms submissions with her in its own session.

## Observations
- Before designing the method's first read, read the "Newest entries" table in observations/README.md; add entries in
  the format given there (2026-11-01: user, via the coordinator; observations/ since 5bf225a).
- When writing to Codex, point it to observations/ as well (2026-11-01: user, via the coordinator).

## Running jobs (2026-11-18)
- gpu-jobs submits method-v4's job requests without asking Hana (her words in gpu-jobs: "新方法 session 让你跑啥你就跑
  不用问我"; docs/sessions/gpu-jobs/notes.md, 9033725). So a CPU read or GPU job agreed with Codex goes straight to
  gpu-jobs; Hana is told in one line. Not covered there: new cards, cancelling or deleting, NCSA Delta.
- Hana asked for both tracks at once (via Codex, 2026-11-18): the entity-vote baseline on stored pools and the design of
  one feedback round.
- Names of the metrics (docs/decisions.md, row 2026-11-30, read again on 2026-12-01 after the slides session pointed
  it out): M/(M+U) is "Coverage", always shown next to H (made-up names); 1 - HR2 = M/(M+U+H) is "Recall", as in the
  prior work (the user in the slides session, 2026-11-30: "既然我们用了 coverage，就把 jaccard 还原成 recall 吧 和前作
  一致"). The name "Jaccard" is dropped. Finished runs and their column names stay.
- Compute is not a constraint for the method (Hana, 2026-11-18: "算力不是我们需要考虑的啊"). A method that recalls more
  true facts is not rejected for its cost; cost is reported, and an equal-compute comparator is kept only to say where a
  gain comes from (e.g. forced starts vs ordinary sampling), never as a reason to drop a gain.
- A partial gain is a result: a method that beats the baselines is run to completion (held-out test) rather than judged
  against an ideal recall (Hana, 2026-11-18: "你不能说他没有达到你理想中想起来 80% 他就没一点用").

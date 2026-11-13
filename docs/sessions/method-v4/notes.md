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

- When a validation run is ready for a GPU, notify the gpu-jobs session directly and say its priority is above BiPO's;
  check every part of the job's configuration ourselves first (the job spec, the code commit, the inputs' hashes, where the
  results are written, that run data goes to Hugging Face and not git) (2026-11-13: user, "直接通知 Gpu 告诉他你这个优先级高过 bipo 你们自己检查好上 gpu 的所有配置 数据怎么推啥的").

## Observations
- Before designing the method's first read, read the "Newest entries" table in observations/README.md; add entries in
  the format given there (2026-11-01: user, via the coordinator; observations/ since 5bf225a).
- When writing to Codex, point it to observations/ as well (2026-11-01: user, via the coordinator).

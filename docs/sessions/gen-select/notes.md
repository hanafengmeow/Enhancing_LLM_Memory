# gen-select: standing instructions

This session runs the advisor's generate-then-select experiment (the teammate's direction, done by Hana) in
gen_select/. Started by the coordinator on 2026-10-26. Each line: the instruction, then (date: source).

## Scope and code
- gen-select is its own experiment in its own top-level folder gen_select/; it imports shared_core and itself, never
  src/elm; never edit core/ or src/elm (ask the coordinator; core-builder owns core/) (2026-10-27/28: user, coordinator).
- Sampling and the n-option question live in gen_select/ (the step that uses them), not in core/ (2026-10-28: user).
- Inputs are copied into gen_select/data/inputs/ with manifest.csv (source, sha256); no reading of the root's data/
  (2026-10-28: user).

## Design (the user's decisions)
- All 9,108 papers; no build / tune / test split; every setting reported, none picked as "the" result (2026-10-27).
- 30 samples per paper; the first run at temperature 0.7 with top-p 0.8 and top-k 20 (Qwen3's recommendation); other
  settings are new experiment files and Runs-table rows, no code change (2026-10-28).
- At most 96 new tokens, as the prior work's Qwen3-32B run (2026-10-28).
- Greedy is its own step, separate from sampling (single responsibility), shared code in src/gen_select/common/; this round's baseline is the copied
  Step 1 greedy answers, not a new greedy run (2026-10-28).
- Sampling: the library's sampler, large mixed batches, one seed per batch (option A, not Gumbel-max) (2026-10-28).
- Step 2: same person as in the prior work (L1-L4 match) (2026-10-28).
- Step 3b choose, the advisor's selection variants 1 and 2 (2026-10-31): all deduplicated lists (choose one) and all
  deduplicated names (choose every author) as numbered options; each paper's options shuffled once with a fixed seed,
  then 3 rotations; the answer by greedy generation only, not truncated; the step records raw answers only (text,
  order, the option at each number): no parsing, labels, votes or picks before the data are seen ("就让它跑了再看").
  The advisor's variant 3 (top k by frequency) waits; top k names by count is a later CPU computation.

## Process
- observations/ (user, 2026-11-01, via the coordinator): before designing an experiment read the "Newest entries"
  table of observations/README.md; when our data show something, add an entry (README format) to generation.md or
  selection.md and a row at the top of the README table; commit only those files and push. Objective only: what the
  data showed, with numbers and source, never what it means.
- No smoke test on the GPU: once code-review passes, the full run is submitted (2026-10-28: "谁说要冒烟了").
- Only the tests that catch a real error; no filler tests (2026-10-28).
- The design doc: the Design Doc tab of the team Google Doc (Team Tracker) and gen_select/docs/designdoc.md
  (2026-10-27/28).
- Raise a risk only when our data show it or it changes the decision (2026-10-28; communication.md).
- Done: full pytest, push, the commit range to the coordinator; code-review checks; gpu-jobs proposes the platform and
  submits after the user's yes (2026-10-28: coordinator).
- Messages (user, 2026-10-28, via the coordinator): answer the user only in this session; then send the coordinator
  one short line (what changed, what waits for the user). Never message other sessions directly: what is needed from
  another session goes to the coordinator in one line, and it forwards.
- Parallel work (user, 2026-11-13: "为什么不能多个子 agent 一起干活", "你把这个记在指导里"): independent pieces of one request
  run at the same time, in background subagents or background commands, never one after another while the user waits.
  Wrong (2026-11-13): a code change, a 25-minute count and a report page done in sequence. Right: the count in the
  background from the first minute, one subagent on the code change, the page written meanwhile.
- A report page follows the outline the user gives, step by step, each step said in full sentences with the one or two
  numbers and the one example that carry it (user, 2026-11-13). Wrong: every table that was computed ("一大堆数据");
  also wrong: a few bullets and one bar chart ("要么写一堆 要么只写一点点"). Right: the user's steps as the headings, a
  short paragraph under each, the supporting figure or table, the rest in a collapsed backup.

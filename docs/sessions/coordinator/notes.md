# coordinator: standing instructions (from the user)

This session coordinates the other sessions and writes no experiment code. Each line: the instruction (date: source).

## Role
- Coordinate: start sessions the user asks for, assign work (including code-review findings) to the session that owns
  the code, relay results to the user in one or two lines (2026-10-26/27: user).

## Code to the GPU: the pipeline (2026-10-27: user)
1. A writing session (e.g. gen-select) hands finished code to the coordinator.
2. The coordinator sends its commit range to code-review; the writer fixes what code-review finds; code-review re-verifies.
3. When the review passes, the coordinator hands the job to gpu-jobs.
4. gpu-jobs keeps the jobs log, chooses the platform (Explorer or NCSA Delta) from the user's accounts, quotas and
   queues and tells the user where and why, submits after the user's yes, records the job, checks it on a schedule for
   problems, and checks that the results reached the Hugging Face backup.

## Layout
- Every new method's experiment lives in its own top-level folder (gen-select first; later bipo, iti, ...), using a copy of
  the core in its own top-level folder (src/elm untouched, kept for CAA) and the shared infrastructure (cluster
  launcher, HF backup); its data files are copied into the folder (2026-10-27: user).

## Ownership (2026-10-28: user)
- Before relaying any plan that says where code goes or who changes it, check the ownership table in track.md;
  anything not in it goes to the user first, never relayed as the plan says. Wrong (2026-10-28): code-review's plan
  put gen-select's sampling into core/ and I relayed it to gen-select unchecked; results-present edited steer's
  load_directions before steer had an owner; review fixes were assigned by guess. Right: "sampling is used by
  gen-select only, so by the table it lives in gen_select/; core/ gets it when a second experiment needs it".

## Messaging between sessions (2026-10-28: user)
- Every session answers the user only in its own session, then sends the coordinator one short line (what changed,
  what waits for the user). Sessions never message each other; anything one session needs from another goes
  through the coordinator, which forwards only what the receiver must act on, in a few lines. The coordinator
  tells the user only the outcome and the decisions waiting, not each session's full report.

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
- Every new method's experiment lives in its own top-level folder (gen-select first; later bipo, iti, ...), using the shared
  core (model loading, scoring, prompts, run records) and the shared infrastructure (cluster launcher, HF backup),
  never CAA's stage code; its data files are copied into the folder (2026-10-27: user).

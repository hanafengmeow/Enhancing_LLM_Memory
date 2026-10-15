---
paths:
  - "config/**"
  - "scripts/cluster/**"
---
# Planning and running experiments

## Before a run
- One experiment = one file in config/experiments/.
- Before submitting any GPU job or paid run, even a short one, show the user the script, settings, papers and expected time, and wait for a yes. (2026-10-08: a job was submitted without asking.)
- Smoke test first: the same command with `--limit 5 --tag smoke-<name>` on the real model, qwen3-32b (about 15 GPU minutes, mostly loading the model). The 0.6B model is no longer kept on the cluster. (2026-10-14: user)
- Paid API calls (OpenRouter) only when the user asked, after stating the papers, requests and estimated cost.
- Results that later stages reuse (answers, groups, splits) must come from the same model setup as those stages: the cluster's original weights, not OpenRouter. (2026-10-08: only 10.6% of OpenRouter answers matched a local run word for word.)

## While a run is going
- Never cancel a running or queued experiment; to try other settings, queue another run and compare. Only exceptions, both done by job.sh: the waiting tasks of a chain are cancelled once every run of the chain is complete, and when a task's Python ends with an error (any non-zero exit except 143 and 137: each waiting task would load the model and fail the same way); a time limit, a memory kill (137) or a STOP before Python cancels nothing. (2026-10-08: every result is informative; 2026-10-14: user, cancel on an error)

## Where to run
- GPU work runs on the Explorer cluster; its rules are in cluster.md and the procedure is the cluster skill.
- When a GPU run is designed, ask whether its items are independent (one paper's result does not depend on another's); if they are, it runs as shards in parallel jobs, merged into the one run the later stages read, and the design says so; the number of shards is a rough estimate from earlier runs (about one shard per hour of work, at most the cards the account may use), never a measurement of its own (today: Step 1 measure, gap and steer shard; vectors needs every paper together and stays one job; CPU stages are not sharded). (2026-10-15: user)

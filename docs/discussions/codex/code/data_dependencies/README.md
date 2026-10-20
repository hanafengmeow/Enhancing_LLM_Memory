# Data that lives only on the cluster, and the code that needs it

**Status:** Raised by the user (2026-10-19): "a lot of the code depends on data stored on the cluster; if the cluster
is cleaned, it is gone". Checked by the assistant the same day (laptop clone, .gitignore, docs/cluster.md); nothing
decided, nothing copied.

## Where the cluster keeps things (Fact, docs/cluster.md section "Where things live")
| Place | Holds | Deleted when |
|---|---|---|
| `~/Enhancing_LLM_Memory` (home, the clone) | code, `data/`, every run folder the jobs write | never purged (RC documentation); home holds at most 75 GB |
| `/courses/CS7980.202710/students/feng.yi3` | the Python environment, the model cache (Qwen3-32B, 65.5 GB) | when the course closes (after final grades) |
| `/scratch/feng.yi3` | nothing of ours | first Tuesday of every month |

So the monthly purge does not touch our data. What goes at course end (model, environment) can be rebuilt: the
model downloads again from Hugging Face, the environment is rebuilt from its spec. The real risk is data that exists
only in the home clone and cost GPU time (and home itself ends with the account; when is unknown).

## What exists only in the cluster clone
| Data | Why not in git | Size | Cost to make again | Code that needs it |
|---|---|---|---|---|
| Raw answers of the unfinished A100 steer run steer/2026-10-18_qwen3-32b_full2_knr (shard folders; 12 layers finished) | an unfinished run is never committed; a complete run commits only answers.jsonl.gz | large (about 1,350 bytes a row; inferred several GB plain) | the most expensive item: tens of GPU hours on 4 A100 cards | the E5 looks (analysis steer-partial, a CPU job on the cluster); evaluate; any per-paper reading of the answers |
| Per-paper differences `diffs_*.pt` of vectors/caa/2026-10-18_qwen3-32b_full_knr | .gitignore (hundreds of MB to GBs) | inferred GBs | one GPU job (56 min, 2026-10-18) | building more vectors from the same differences (`diffs_run`: the _kn, _k and full2 rebuilds); any CPU check of per-paper directions |
| `states_tune.pt` of the pilot vectors runs | .gitignore (about 1 GB) | about 1 GB | a GPU job | analysis E4 only (closed) |
| Job logs `~/elm_logs` | outside the repo | small | cannot be redone | none; their numbers (speed, ends) are copied into docs/runs/gpu_log.md |

A copy outside the cluster exists for one piece only: the layer-24 answers of the A100 run,
`full2_knr_L24_answers.jsonl(.gz)` in `~/Desktop/NEU/Capstone/ELM_TrainningData/` (outside the repo, never to git).

## What is safe in git (Fact: present on the laptop, data/runs 433 MB)
Step 1 answers (filter), the labels, split v3, the gap rows, the aggregated vectors (`vectors_*.pt`, about 1 MB
each), every analysis run (the E5 summaries included). From these plus the model, every steering run can be run
again; nothing upstream of steering needs the cluster's copies.

## Options (Proposed, not decided)
| Option | Gives | Costs |
|---|---|---|
| A. Copy the A100 run's shard folders (compressed) and the knr diffs to Google Drive or the laptop | the expensive data survives the account | the user's disk or Drive space; a download the user does |
| B. Commit them to git in parts under 50 MB (as coauthors_cache is) | one place for everything | repository size grows by GBs; GitHub limits |
| C. Keep them only on the cluster | nothing to do | lost with the account or an accident (home is not described as backed up: unknown) |

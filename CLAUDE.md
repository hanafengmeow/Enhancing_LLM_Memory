# Enhancing_LLM_Memory

NEU capstone: activation steering for long-tail authorship recall, built on the
"Dreaming Up Authors" release (Zhong et al.). Single-user project, not shared. Private GitHub repo:
hanafengmeow/Enhancing_LLM_Memory (since 2026-10-13). Topics under discussion: docs/discussions/.
State: @HANDOFF.md | Design: @docs/experiment_design.md | Next steps: @docs/next_steps.md

## Most important: how to talk to the user (every session, every reply)
- Be concise and speak plainly: conclusion first, each point said once, never restated in other words or
  circled back to, no unexplained jargon; details only when asked. communication.md has the rest; this line
  stays in CLAUDE.md at the user's request. (2026-12-08: user, "be concise when talking, speak plainly, do not go round in circles")

## Never
- STRICTEST RULE: never write Chinese into anything that is committed, pushed or sent to a cluster: repository
  files, commit messages, job specs, scripts, comments, notes, quotes of the user (render them in English). Only
  replies to the user in chat are Chinese. Before every commit, check the diff and the message for Chinese
  characters; every subagent brief repeats this rule. Chinese written before 2026-12-09 stays as it is.
  (2026-12-09: user, "from now on strictly none; this is the strictest rule")
- STRICT: never download model weights onto the user's laptop, for any reason (not to relay them to a cluster, not to
  test, not "only the small one"). Weights are downloaded only on a cluster, by its own download. When a cluster cannot
  download a model (gated repository, token without access): stop, tell the user what to change, and wait. Only
  tokenizer/config files of a few MB may be read on the laptop for a check, into a scratch folder, deleted after;
  details in cluster.md. (2026-12-16: user, "write a strict rule: no downloading models onto the local computer!!!")
- Never write under ../dataset/ (the old team's repo). Read only.
- Never read, print or copy .env.
- Never make a paid API call unless the user asked for that run in this conversation.
- Never change data/external/, src/elm/vendor/, core/src/shared_core/vendor/, a finished run, or a split a run has used.
- Never move, rename or delete project files without a plan the user approved.
- Never install anything into the cluster home folder (~/.local), and never type the cluster password; see cluster.md.

## Pipeline of version 3, CAA (same names in src/elm/stages/, scripts/, tests/ and data/)
Step 0 prepare → Step 1 filter → label → split → Step 1.5 gap → Step 2 vectors → Step 3 steer → Step 4 evaluate;
side stage: analysis (reads any finished run; not a step)
New methods: core/ (package shared_core, a copy of src/elm's core) and one folder per experiment at the root, listed in experiments.txt (gen_select/; later bipo/, iti/), laid out by step, each importing shared_core only; src/elm is not changed for them (structure.md section 6).

## Rules by topic (.claude/rules/; each file loads by itself for the paths shown)
| Before you…                                   | Read           | Loads by itself for                     |
|-----------------------------------------------|----------------|-----------------------------------------|
| create a file or folder                       | structure.md   | src/ scripts/ tests/ config/ (and core/, each experiment's) |
| write or change code                          | code.md        | src/ scripts/ tests/ (and core/, each experiment's) |
| read or write results, runs, splits           | data.md        | data/ (and core/, each experiment's) |
| plan or run an experiment (GPU, API)          | experiments.md | config/ scripts/cluster/                |
| use the Explorer cluster                      | cluster.md     | scripts/cluster/ docs/cluster_explorer.md |
| draw a figure (run, doc or slide)             | figures.md     | */figures.py common/plots.py scripts/figures.py |
| write README, HANDOFF, decisions, stage docs  | docs.md        | any .md file                            |
| start any task (skills, parallel agents, git) | working.md     | always loaded                           |
| think about, plan or discuss the research     | research.md    | always loaded                           |
| write any reply to the user                   | communication.md | always loaded                         |
| say a task is done                            | done.md        | always loaded                           |

## Skills (.claude/skills/)
- add-rule: whenever the user asks to add, change or remember a rule. Rules never go into this file.
- new-stage: whenever a new pipeline stage is added.
- cluster: whenever work touches the Explorer cluster (connect, submit, watch, bring results back, rebuild after the purge).
- feedback: whenever the user corrects Claude or repeats a complaint; makes the rule that failed concrete.
- meeting-report: for the results session, whenever a meeting note, a progress deck or a course update is planned or written.
- review-change: whenever a commit range or branch is to be reviewed (a session's range before code is done, or main since the last reviewed commit); subagents find and verify, the author fixes.
- paper-check: before report text goes into Overleaf or is called done, and again after every rewrite (meaning changes); traces every number to its run file, checks claims against the statistics and citations against references.bib; read-only.

Subagents may not receive these files: when delegating, name the files they must read first.

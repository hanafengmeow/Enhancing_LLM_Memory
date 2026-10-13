# Decisions

Append only, newest at the bottom. Tentative decisions say so.

| Date | Decision | Reason |
|---|---|---|
| 2026-10-02 | Use the old team's papers, prompts and scoring; their scorer is vendored in src/elm/vendor. | Numbers stay comparable: our scoring reproduces their HR2 on 9,096 of 9,108 papers. |
| 2026-10-05 | "Knows" (strict rule) = random_field MC right in both shuffles AND the no-title control not right. | The no-title control is right in both shuffles 36% of the time (chance 6%): the MC is partly solvable from surface cues. |
| 2026-10-05 | collaborator_swap stays a 286-item sample. | Semantic Scholar API key rejected; a full fetch would take about 44 hours. |
| 2026-10-05 | Step 1 on all 9,108 papers via OpenRouter with Qwen3-32B. | Screen before using GPUs (advice from Tamir). |
| 2026-10-07 | Steering starts with citation bins 257–4,096. | Expected sweet spot, with enough knows-but-can't-say papers. |
| 2026-10-07 | Split per citation bin: 50% build, 10% tune, 40% test (seed 42), plus already-right and unknown sets. | Choose layer and strength on tune, report on test. |
| 2026-10-07 | Build both false-list variants: one name swapped, all names swapped. | Unknown which gives the better vector; reading states is cheap. |
| 2026-10-07 | Contrast B: states at matched minus hallucinated names in the model's own open answer. Tentative: the user may change it. | Pushes the process (recall vs make up), not specific names. |
| 2026-10-07 | BiPO's unwanted answer = the model's own wrong answer. | It is the error the model actually makes. |
| 2026-10-07 | ITI deprioritised. | It pushes a truth signal, not retrieval. |
| 2026-10-07 | Step 1.5 (gap): log-probability of the true list vs the model's own answer. | Measures how far each paper is from being said. |
| 2026-10-08 | Layout: named stages (no numbers), layered code, rules in .claude/rules/, metrics documented per stage. No git, no backup. | Findability and growth; single user. |
| 2026-10-08 | Split groups renamed: sanity → already_right, negative → unknown. | Names say what the groups are. |
| 2026-10-08 | Step 1.5 is called "gap". | "logprob" read like probing. |
| 2026-10-08 | Redo all of Step 1 (open question + all four MC modes) on the cluster's original Qwen3-32B for all 9,108 papers; later stages use these answers and a new split v2. | Only 10.6% of OpenRouter answers match the old team's local run word for word; about 20% of already-right papers change group. |
| 2026-10-08 | Cluster jobs use the Slurm account cs7980.202710 (the capstone course), not the default cs5180.202710. | Capstone work should not use another course's allocation. |
| 2026-10-08 | CAA = the 2-option MC contrast only (one_swap, all_swap), the default. open_names ("contrast B") is not CAA: built only when named, in a run of its own; the steer stage leaves its vectors out unless named. | CAA is built from MC prompts; contrast B must never slip into a CAA result. |
| 2026-10-08 | Vector run folders by method group: CAA runs (one_swap, all_swap and their controls) in `data/runs/vectors/caa/`, a run of open_names alone in `data/runs/vectors/open_names/`. Replaces the shared `vectors/contrast/` folder. | Contrast B must not sit in the CAA folder. |
| 2026-10-08 | Layer choice: first a fast screen of every layer with `--score-only` (change of log p(true list) under steering, no answers generated), then answers only on the best layers. | Screening all 64 layers with generated answers would take ~18 h. |
| 2026-10-08 | Use git with a private GitHub repo, set up after the reorganisation (replaces "no git"). run.json records the git commit; cluster jobs push their results. | Moves code to the cluster and results back without a terminal; history and undo. |
| 2026-10-08 | Vector runs of the contrast methods share one method folder, `data/runs/vectors/contrast/<run id>/`: every contrast variant of the run plus the random and old-style controls built against them. A future method with its own pipeline (e.g. BiPO) gets its own folder. | The steer stage reads one vectors run with its controls; the random controls are scaled to the run's first mean vector. |
| 2026-10-08 | Upstream checks compare model names (`qwen/qwen3-32b` and `Qwen/Qwen3-32B` are both `qwen3-32b`); a smoke test (`--limit`) only warns about another model and does not take the experiment's tag; an upstream run from OpenRouter gets a warning. | The documented smoke test (same command, qwen3-0.6b, --limit 5) must run against the real upstream runs without touching the real run's folder. |
| 2026-10-08 | Chained cluster jobs (`submit.sh --chain N`, a serial job array) share the submission date as their run date (`ELM_RUN_DATE`), so every task continues the same run folder; when the command finishes, the waiting tasks are cancelled. | Run ids start with the date; a task starting the next day must not open a new run. |
| 2026-10-08 | Split v1's `unknown` sample keeps its old seed text (`<seed>-negative`) after the rename. | So v1 rebuilds byte for byte (same papers). |

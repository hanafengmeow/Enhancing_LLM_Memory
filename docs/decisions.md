# Decisions

Current decisions only. When a decision changes, edit or delete its line in the same commit; the git
history keeps every old version (`git log -p docs/decisions.md`). Tentative decisions say so.

| Date | Decision | Reason |
|---|---|---|
| 2026-10-02 | Use the old team's papers, prompts and scoring; their scorer is vendored in src/elm/vendor. | Numbers stay comparable: our scoring reproduces their HR2 on 9,096 of 9,108 papers. |
| 2026-10-05 | Under review in the CAA plan: "knows" (strict rule) = random_field MC right in both shuffles AND the no-title control not right. | The no-title control is right in both shuffles 36% of the time (chance 6%): the MC is partly solvable from surface cues. |
| 2026-10-05 | collaborator_swap stays a 286-item sample. | Semantic Scholar API key rejected; a full fetch would take about 44 hours. |
| 2026-10-07 | Split per citation bin: 50% build, 10% tune, 40% test (seed 42), plus already-right and unknown sets. | Choose layer and strength on tune, report on test. |
| 2026-10-07 | BiPO's unwanted answer = the model's own wrong answer. | It is the error the model actually makes. |
| 2026-10-07 | Step 1.5 (gap): log-probability of the true list vs the model's own answer. | Measures how far each paper is from being said. |
| 2026-10-08 | Layout: named stages (no numbers), layered code, rules in .claude/rules/, metrics documented per stage. No backup copies. | Findability and growth; single user. |
| 2026-10-08 | Split groups named already_right and unknown. | Names say what the groups are. |
| 2026-10-08 | Step 1.5 is called "gap". | "logprob" read like probing. |
| 2026-10-08 | Redo all of Step 1 on the cluster's original Qwen3-32B for all 9,108 papers; later stages use these answers and a new split v2. | Only 10.6% of OpenRouter answers match the old team's local run word for word; about 20% of already-right papers change group. |
| 2026-10-08 | Cluster jobs use the Slurm account cs7980.202710 (the capstone course), not the default cs5180.202710. | Capstone work should not use another course's allocation. |
| 2026-10-08 | CAA = the 2-option multiple-choice contrast only. open_names ("contrast B") is not CAA: built only when named, in a run of its own; the steer stage leaves its vectors out unless named. | CAA is built from MC prompts; contrast B must never slip into a CAA result. |
| 2026-10-08 | Vector run folders by method group: CAA runs in `data/runs/vectors/caa/`, a run of open_names alone in `data/runs/vectors/open_names/`; a method with its own pipeline (e.g. BiPO) gets its own folder. | Contrast B must not sit in the CAA folder. |
| 2026-10-08 | Layer choice: first a fast screen of every layer with `--score-only` (change of log p(true list), no answers generated), then answers only on the best layers. | Screening all 64 layers with generated answers would take ~18 h. |
| 2026-10-08 | Upstream checks compare model names (`qwen/qwen3-32b` and `Qwen/Qwen3-32B` are both `qwen3-32b`); a smoke test (`--limit`) only warns about another model and does not take the experiment's tag; an upstream run from OpenRouter gets a warning. | The documented smoke test must run against the real upstream runs without touching the real run's folder. |
| 2026-10-08 | Chained cluster jobs (`submit.sh --chain N`) share the submission date as their run date (`ELM_RUN_DATE`); when the command finishes, the waiting tasks are cancelled. | Run ids start with the date; a task starting the next day must not open a new run. |
| 2026-10-08 | Split v1's `unknown` sample keeps its old seed text (`<seed>-negative`) after the rename. | So v1 rebuilds byte for byte (same papers). |
| 2026-10-13 | The first CAA experiment is redesigned from scratch (plan under discussion in docs/discussions/caa/). The 10/8 cluster runs (vectors, firstlook, layer screens) were only a test that the cluster works: not copied back, not used. | The recognition test, the metrics and the controls of the first design were found unsound (2026-10-13 review). |
| 2026-10-13 | Tentative, final with the CAA plan: steering covers all 13 citation bins; no "popular" or "medium" band is defined in advance, bands come from results. | We do not know beforehand where steering helps; low bins also serve as a check. |
| 2026-10-13 | The old team's cross-paper vector ("old_style": known papers minus unknown papers) is not used, not even as a control. | It mixes knowing with fame and everything else that differs between the groups. |
| 2026-10-13 | ITI is not deprioritised; it is parked until the CAA redesign is done (docs/discussions/iti/). | The proposal promises it and the user wants it. |
| 2026-10-13 | Code and results are in the private GitHub repo hanafengmeow/Enhancing_LLM_Memory; run.json records the commit. | History, undo, and moving code to the cluster. |
| 2026-10-13 | docs/decisions.md keeps current decisions only; old versions live in git. | One place for what is true now. |
| 2026-10-13 | Scope: this work covers steering only. Plans do not include or coordinate with the teammates' directions (recognition measurement and generate-then-select; J-Lens). | User: "我们不管 minyan 我们只做 steering 相关的东西". |
| 2026-10-13 | The research goal: models hold much long-tail knowledge they cannot recall; can steering strengthen recall so the model says it? Paper authorship is only the testbed: "holds" = picks the true author list in the multiple-choice question, "cannot recall" = cannot name the authors in the open question. The multiple-choice check is a tool for choosing papers, improved only as far as the steering experiment needs. | User: plan v2 drifted toward studying why the model picks the right list; authors are a concrete stand-in for held-but-unrecalled knowledge. |
| 2026-10-14 | The multiple-choice check uses the real title only: the title-hidden and similar-title controls are dropped. | A guessing model passes a 4-order control by chance 26% of the time; the similar title is weak (median overlap 0.23); the steering result does not need a per-paper cue label (plan_v3.md section 9). |
| 2026-10-14 | Split blocks: papers whose authors share surname + first initial + field stay in one part. | Surname + initial alone chains 33.4% of papers into one block; full names split the same person. |
| 2026-10-14 | No metric is declared primary before the data are seen; every metric is recorded; the rule that picks the setting and the test criterion are written with the user after tuning and before the test. | User: "能想到的都记录上 之后来看"; the test still runs once with a rule fixed beforehand. |
| 2026-10-14 | Titles that name a country are not flagged or treated apart. | 1.8% of papers; the control group and the curves over citations cover them. |
| 2026-10-14 | Smoke tests and tiny-model tests run on the cluster; nothing is downloaded to the laptop for them. | User. |
| 2026-10-14 | Co-author lists are fetched from Semantic Scholar without a key (paper batch + author papers endpoints) by scripts/prepare/fetch_coauthors.py, run by the user in Claude's cloud environment, never on the laptop; the summary coauthors.jsonl is committed, the raw cache stays outside git. | Needed for the coauthor kind of the multiple choice; verified free and keyless on 2026-10-14. |
| 2026-10-14 | Every GPU stage stores all raw measurements (per paper, setting, candidate, token), never only summaries. | User: a later adjustment must be computable from the stored data. |
| 2026-10-14 | The screen runs as one pass over the whole grid if the speed test shows it fits in about three 8-hour jobs; otherwise two rounds keeping 16 cells. | One pass is at least as accurate; two rounds only save GPU time. |
| 2026-10-14 | Code has no version folders: one implementation per job, replaced in place, git keeps history; versions live in data (split names, run ids) and config tags. The new option builders are separate files from the old ones. | User's question on repo structure; data.md and structure.md. |

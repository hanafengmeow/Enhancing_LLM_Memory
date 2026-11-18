# Study first_step: does a rescue change the answer's first name?

Prediction 1 of the early-commitment hypothesis (docs/discussions/codex/design/
2026-11-17_claude_are_we_searching_or_pushing.md). The hypothesis: long-tail recall fails mainly at the answer's first
step; an intervention that helps does so by changing that step.

Example: "Where was X born?" The model starts the city with a common first token and continues from it. A rescue
should then begin with a different first token.

Here, on stored outputs only (CPU, `scripts/first_step/run.py`, `config/first_step.yaml`):

- **BiPO all_build L24 on every tune paper:** baseline against the epoch-18 push, and baseline against four random
  pushes of the same strength (the null for how often any push changes the first name).
- **Routes v2 on the 176 cold known tune papers:** greedy against the answer each pool and selector returned.

Per paper (`analysis.py`):

- the status: rescued, lost, both0 or both_pos;
- whether the first name changed;
- whether the new or the reference first name is a true author;
- the position of the first true author.

Results are summarised by group and by citation band. What would refute the prediction: rescues mostly keep the
reference's first name and gain a later true name, at about the rate random pushes change first names.

## Runs

| Run | What |
|---|---|
| 2026-11-18_qwen3-32b_early-commitment-p1 | Slurm 11965134, code 1c7e037: observations/interventions.md, first-step-change-and-rescue |

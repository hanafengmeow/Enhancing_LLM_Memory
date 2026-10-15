# CAA: the first steering experiment, redesigned (current focus)

**Status (2026-10-13):** plan v3 (revision 2) is the current proposal, written after two rounds of the user's
questions; it waits for the user's OK on six points (plan_v3.md section 12). Plan v2 is withdrawn (it drifted toward
measuring recognition; its files stay until plan v3 is approved, then move to an archive). Nothing has run and no
new code exists. References by step: docs/references/README.md.

| File | What |
|---|---|
| [plan_v3.md](plan_v3.md) | **the current proposal (revision 2)**: goal, exact definitions, pipeline, fast score, vectors, screens, metrics, what was dropped and why, six questions for the user |
| [plan_v3_code.md](plan_v3_code.md) | the code, data and pipeline design behind plan v3: modules, file contracts, the setting grid, the hook, tests, GPU jobs, changes needing approval |
| [prereg.md](prereg.md) | **template** (every TODO is a placeholder): the pre-registration of the test, filled with the user after the tune results and before the test runs; the evaluate stage refuses the test config while a TODO remains |
| [plan_v2.md](plan_v2.md) | withdrawn: overview of plan v2 |
| [plan_v2_measurement.md](plan_v2_measurement.md) | withdrawn: split v2, speed test, measure stage, label stage |
| [plan_v2_steering.md](plan_v2_steering.md) | withdrawn: contrasts, aggregation, strength, positions, controls; vectors, screen, confirm, test |
| [plan_v2_metrics.md](plan_v2_metrics.md) | withdrawn: metrics per stage, endpoints, chance correction, statistics |
| [plan_v2_files_and_reuse.md](plan_v2_files_and_reuse.md) | withdrawn: outputs, code, reuse, parallel work, pre-mortem, departures from the proposal |
| [code_audit_2026-10-14.md](code_audit_2026-10-14.md) | the whole-codebase audit of 2026-10-14 (six auditors): every finding classed fix / needs OK / needs decision / rejected, and the rule changes proposed; proposed, waiting for the user |
| [review_2026-10-14.md](review_2026-10-14.md) | the external review of 2026-10-14: verified facts, verdicts, what changed in revision 4 |
| [audit_2026-10-13.md](audit_2026-10-13.md) | the audit and the verdict on each point; sources in audit_2026-10-13_sources/ |
| [proposal_vs_code_2026-10-13.md](proposal_vs_code_2026-10-13.md) | 30 places where the submitted proposal and the code differ |

## Decisions and open questions

- Current decisions: [../../decisions.md](../../decisions.md) (CAA rows: 10/07 split; 10/08 what counts as CAA
  and the vector folders; 10/13 redesign, all bins, no old-style vector, ITI parked, steering only, the research
  question as the user defined it).
- Open questions for the user: [plan_v3.md](plan_v3.md), section "Waiting for the user". Plan v2's nine decisions
  are withdrawn.

## Raised by the user (2026-10-13)

Short answers were given in chat on 2026-10-13; the long versions below are in the withdrawn plan v2 files.

| Question | Where |
|---|---|
| Was Step 1 re-run on the cluster? (only a 100-paper trial, 10/8) | plan_v2_measurement.md 3 |
| Are the per-bin counts the original dataset's? (yes: the old team's stratified sample) | plan_v2.md, setting |
| Why are the 0-2-bin "recognitions" probably false? | plan_v2.md 1 |
| Run all data, no bin selection? | plan_v2.md 2 |
| Does the proposal have the four questions? (yes, Q1-Q4, p.3) | plan_v2.md 2 |
| Is the option construction overturned? What is the likelihood test for? How to grade recognition? | plan_v2.md 3; plan_v2_measurement.md 3-4 |
| How did the old team filter, and what was their stricter list? | plan_v2_measurement.md 5 |
| The non-HMU grading of "does the model remember" (the four failure profiles) | plan_v2_measurement.md 4.5 |
| Real collaborator vs real team | plan_v2_measurement.md 5 |
| C1 asked four times? C2 with the own answer? C3 without true names? C0 removed | plan_v2_steering.md 1 |
| Aggregation, rethought | plan_v2_steering.md 2 |
| Fixing the 10/8 comparisons; "generated only" and the first token | plan_v2_steering.md 3-4 |
| "Separates the two sides on unseen papers" | plan_v2_steering.md 5 |
| Which metrics matter, and which were missing | plan_v2_metrics.md |
| No popular/medium bands in advance | plan_v2.md 2; plan_v2_metrics.md 7 |

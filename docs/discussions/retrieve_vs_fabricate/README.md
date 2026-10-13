# Retrieve vs fabricate: probe whether the model is making a name up or retrieving it, then steer on that

**Status:** The idea was raised by the user on 2026-10-08. The concrete design, data checks, math, four algorithms,
a new metric and framing options were proposed by the assistant the same day (session B, 16e4e147); the user has
not confirmed them. Scope set by the user: steering only. Nothing has been run and there is no code. Parked while the
CAA experiment is redesigned (it is the basis of "our ITI", see [../iti/](../iti/)).

## Files

| File | What is in it |
|---|---|
| [idea_and_data.md](idea_and_data.md) | The user's idea; the first concrete plan; where to read the state (before the name vs on it); data counts (mixed answers, name positions, "made-up" names that are real researchers); risks; the user's questions |
| [math_and_algorithms.md](math_and_algorithms.md) | Four math notes (probe direction vs push direction with a worked example, how far to push, which papers can be rescued, the gate threshold) and four algorithms with the suggested order |
| [metric_and_framing.md](metric_and_framing.md) | Why HR2 fails here, the proposed Truth x Info metric with a worked example, framing options, new methods A-F, decisions the user made |

## Decided vs proposed at a glance

| Item | State | When (UTC, 2026-10-08) |
|---|---|---|
| Probe "making up vs retrieving", then push based on it | Raised by the user | 15:51 |
| Scope: steering only; teammates' directions and multiple sampling are out | Decided (user, 2026-10-08) | 16:51 |
| Settle the high level before details | Decided (user, 2026-10-08) | 17:05 |
| The metric need not be HR2; set up our own, modelled on ITI | Raised by the user; the form is open | 17:05 |
| Read the state just before each name; three-way name labels; add the 517 outside-split mixed answers | Proposed (assistant), not decided | 15:54, 16:46, 17:16 |
| Use the probe only as a gate; choose the push direction by causal effect | Proposed (assistant), not decided | 16:46, 16:53, 17:10 |
| Truth x Info as the main metric | Proposed (assistant), not confirmed | 17:10 |
| "Our ITI" framing (three sentences, three research questions) | Proposed (assistant), not confirmed | 17:10 |
| Four algorithms, algorithm 1 first | Proposed (assistant); its last question is unanswered | 21:36 |
| Changes to the proposal (tuning metric, data, author-disjoint split) | Proposed (assistant); not made; the proposal was already submitted (14:59:54Z) | 16:46, 16:53 |

## Related

- "Our ITI" and the questions for the professor: [../iti/proposal_and_questions.md](../iti/proposal_and_questions.md)
- The literature behind the feasibility check: [../literature/](../literature/)
- The CAA plan v2 also reads the state before the name in an exploratory contrast (items 8 and 9 of
  [../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md)).
- Algorithm 1 and BiPO share the per-token vs whole-list log-probability question: [../bipo/notes.md](../bipo/notes.md)

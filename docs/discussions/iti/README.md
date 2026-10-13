# ITI: what the original method does, what our proposal promises, and our own "ITI" idea

**Status:** Not deprioritised (user, 2026-10-13); parked while the CAA experiment is redesigned; no code yet.

## Files

| File | What is in it |
|---|---|
| [original_and_followups.md](original_and_followups.md) | Li et al. 2023 step by step and its results; later methods (Truth Forest, NL-ITI, ACT, LITO, function vectors, TruthX, SADI, TruthFlow, CAST, FASB, AdaSteer, HACK, LoFiT, SEA) with key numbers; what the literature says about ITI and recall |
| [proposal_and_questions.md](proposal_and_questions.md) | What the submitted proposal (3.4.3) promises and how its K and α values got in; the four questions prepared for the professor; the "our ITI" idea |

## History

| Date | What | Label | Source |
|---|---|---|---|
| 2026-10-05 | The professor brought up ITI. | Fact | session B (16e4e147), 2026-10-08 15:41 |
| 2026-10-07 | "ITI deprioritised" in the earlier plan (in memory, and an old docs/decisions.md line that the 2026-10-13 line replaced). | Decided then, now replaced | session B, 2026-10-08 04:20 (summary of memory); the 2026-10-13 catch-up brief (old decisions.md line) |
| 2026-10-08 | Section 3.4.3 written into the proposal: per-head probes on the MC texts, K ∈ {16, 48, 96}, α ∈ {5, 10, 15}. Proposal submitted 14:59:54Z. | Fact | session B; Canvas (session D, 58531d5f) |
| 2026-10-08 | Meeting prep: how ITI works, its follow-ups, four questions for the professor. | Proposed (assistant) | session B, 15:41 |
| 2026-10-08 | The user's idea: probe "making up vs retrieving", then push on it. The assistant turned it into "our ITI". | Raised by the user (15:51); "our ITI" Proposed (assistant, 17:10) | session B |
| 2026-10-13 | "ITI is not deprioritised; it is parked until the CAA redesign is done." Reason: the proposal promises it and the user wants it. | Decided (user, 2026-10-13) | [../../decisions.md](../../decisions.md) |

## Open questions to settle before ITI work starts

These are the open points found in the sources; none has an answer yet.
- Which data selects the heads: the MC texts (as in the proposal) or the model's own true vs made-up names (question 1
  for the professor; "our ITI")?
- Rank heads by probe accuracy or by causal effect (question 2)?
- One shared direction or one per group (question 3)? Fixed or adaptive strength, gated or always on (question 4)?
- The K and α grids in the proposal were the assistant's defaults; the user never confirmed the numbers.

## Related

- The probing idea, data counts, math and algorithms: [../retrieve_vs_fabricate/](../retrieve_vs_fabricate/)
- Full literature reports: [../literature/](../literature/)
- Proposal vs code (item 22: no ITI code): [../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md)
- The σ-based strength of ITI ("α counts standard deviations") is one of the vector-scaling options discussed for CAA
  on 2026-10-08 (session A 78154130, 22:28: "k x the standard deviation of the projection"); see [../caa/](../caa/).

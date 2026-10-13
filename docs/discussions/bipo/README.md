# BiPO: the trained steering vector promised in the proposal, parked while the CAA work goes on

**Status:** Promised in the submitted proposal (3.4.4, weeks of 11/2 to 11/16 in its timeline). No code: no
`stages/vectors/methods/bipo.py`, no training loop (item 23 of the CAA list). Parked: not part of the current CAA work
(HANDOFF, 2026-10-13, "Later (not CAA)"). One inconsistency must be settled before any code: per-token or whole-list
log-probability.

## Files

| File | What is in it |
|---|---|
| [notes.md](notes.md) | What the proposal promises (objective, y+ = true list, y- = the model's own wrong answer, layers, β and epochs); how each choice was made; the per-token vs whole-list inconsistency with a worked example; the memorisation risk; links to the math notes and the literature |

## Open points

| Point | State |
|---|---|
| Per-token average or whole-list log-probability in the objective (Eq. 15 vs Eq. 16) | Not decided |
| The two-best-CAA-layers rule and the β and epoch grids | The assistant's defaults (2026-10-08); the user never confirmed the values |
| y- must come from the cluster model's own answers (after Step 1 is rerun on the cluster) | Rule (`.claude/rules/experiments.md`); those answers do not exist yet |
| Author overlap between build and test papers (memorisation) | Proposed fix (author-disjoint split), not decided |

## Related

- Proposal vs code list (items 15, 23, 24): [../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md)
- Algorithm 1 ("BiPO's first step plus a KL constraint"): [../retrieve_vs_fabricate/math_and_algorithms.md](../retrieve_vs_fabricate/math_and_algorithms.md)

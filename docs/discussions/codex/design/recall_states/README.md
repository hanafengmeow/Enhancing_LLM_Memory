# The model's "recalling" state: true vs made-up names in its own answers

**Status:** Raised by the user (2026-10-08, again 2026-10-19); Proposed (assistant, 2026-10-19), not decided.
Earlier notes: [../../../retrieve_vs_fabricate/](../../../retrieve_vs_fabricate/).

## Data (Fact, computed 2026-10-19 from filter/2026-10-15_qwen3-32b_v3-measure-a100 and split v3)
| Group, part | Papers | At least one true name | Mixed answers (true and made-up names) | True names | Made-up names |
|---|---|---|---|---|---|
| known, build | 2,840 | 267 | 259 | 360 | 14,163 |
| known, tune | 566 | 43 | 43 | 49 | 2,524 |
| recalled, build | 109 | 109 | 38 | 230 | 40 |

Share of known build papers with a mixed answer, by citation bin: 2% (0-2) rising to 31% (4097+).

## Proposed steps
1. Read the state just before each name ("; ") in the 259 mixed answers (teacher forcing, GPU minutes, estimate).
2. Probe true vs made-up, grouped by paper; beat name position, common surname and entropy baselines (go / no-go).
3. Only if 2 passes: push along (before true) - (before made-up), paired within the paper; judge by M on the 566
   known tune papers, reported separately for the 43 with a true name and the 523 without.

## Open points raised by the user (2026-10-19)
- Many "made-up" names are real collaborators (misattributed, not invented): label three classes with
  data/prepared/coauthors.jsonl (the first author's co-authors).
- Papers with no true name have no "recalling" state of their own: cued recall (give the first author, read the
  state when the rest comes out) or teacher forcing are the alternatives to the multiple choice.

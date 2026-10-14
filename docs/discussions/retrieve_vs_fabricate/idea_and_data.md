# Retrieve vs fabricate: the idea, where to read, data counts and risks

All times are UTC, session B (16e4e147), 2026-10-08, unless another source is named.

## 1. The idea

Raised by the user (15:51), after she said the assistant was only copying methods from papers and should design
from our own problem and data:

> Couldn't we probe whether the model is more likely making a name up or trying to retrieve it from memory, and
> then push based on that?

## 2. The first concrete plan (Proposed (assistant, 15:54), not decided)

1. **Labels.** Each name in the model's own answer is "retrieving" if it is a true author, otherwise "making up".
   Example: an 11-author paper; the model answers "James A. Hamilton; Sarah L. Thompson; Michael R. Johnson"; none is
   a true author, so all three are "making up".
2. **Where to read.** At the position just before each name (for example at "; "), where the model decides whom to
   write next. Not on the name: at the token "James" the name is already chosen, and a probe could just learn
   "James is a common made-up name". The current open_names code reads the name's first token.
3. **Probe.** One linear probe per layer (per head for ITI) that predicts "the next name will be made up"; AUC on
   held-out papers (0.5 = chance, 1 = perfect). Baseline: the model's own uncertainty (entropy of the next token);
   the probe must beat it. Sanity check: "making up" almost always on unknown papers, mostly "retrieving" on
   already_right papers.
4. **Go/no-go first.** It only re-reads stored answers, nothing is generated, so it is cheap. If AUC is about 0.5 at
   every layer, the model does not separate the two inside, and pushing along it is unlikely to work.
5. **Direction.** v = mean state before true names - mean state before made-up names.
6. **Gate.** Before each name the probe gives p = P(the next name is made up); add α·v when p is high (or let the
   strength follow p). Compare with "always push".
7. **Checks.** Target papers: M (true names) up, H (made-up names) down. Unknown papers: no true names should
   appear; if H goes up, the direction means "more confident", not "retrieve" (ideally the model writes fewer names).
   -v (toward making up) should hurt already_right papers.

Why the gate mostly protects already_right papers: in target papers 97% of names are made up, so the gate would be
on almost all the time; in already_right papers it should rarely fire.

## 3. Where to read the state

| Position | For | Against |
|---|---|---|
| Just before the name (e.g. "; ") | The decision point. Nobody has measured it (probe report Q1). | Also carries the previous name and the "this whole answer is made up" state (88% of target answers name no true author); may be weak (16:46). |
| First token of the name | Where open_names and the proposal (Eq. 5) read. Probes on entity tokens reach AUROC 0.84-0.92 in the literature. | The name is already chosen. |
| Surname / last token | Orgad et al.: the last token of the exact answer beats its first token and the token before it. | After the choice. |

- Proposed (assistant, 16:46): measure all three; add controls for "was the previous name right" and "which
  position in the list".
- Fact (literature): Zhong et al. probed after each generated name in Qwen3-32B: AUROC 0.814, AUPRC lift only 1.019
  (2.7% of names are true). Before the answer starts: 0.73-0.80. Closest evidence for the point before an entity:
  sampling from there gives about 0.71. The probe report infers a probe at "; " "will probably land nearer 0.7 than 0.9".
- The CAA list notes the same issue in the proposal text (item 8): it calls the name's first token "the point at which
  the model commits", but the commit point is one position earlier. See
  [../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md).

## 4. Data counts (Fact)

Computed in session B (15:53 and 17:15) from the OpenRouter Qwen3-32B run `data/runs/filter/2026-10-05_qwen3-32b_full`
and split v1. M = true authors named, H = made-up names. "Mixed" = an answer with at least one of each.

| Group | Papers | M | H | Share of names that are true | Mixed answers (M in them / H in them) | Papers with M = 0 |
|---|---|---|---|---|---|---|
| already_right | 148 | 300 | 52 | 0.852 | 46 (86 / 52) | 0 |
| build | 472 | 70 | 2,256 | 0.030 | 55 (68 / 360) | 416 (88%) |
| tune | 94 | 9 | 464 | 0.019 | 9 (9 / 44) | 85 |
| test | 377 | 65 | 1,761 | 0.036 | 57 (65 / 262) | 320 |
| unknown | 300 | 7 | 1,708 | 0.004 | 4 | 295 |
| outside split v1 | 7,717 | - | - | - | 517 (642 / 2,921) | - |

Where the true name sits in mixed answers (17:15):

| Mixed answers | 1st name | 2nd | 3rd | 4th or later | A true name is the paper's first author | First written name is true |
|---|---|---|---|---|---|---|
| build (55 papers, 68 true names) | 24 | 12 | 12 | 20 | 44% | 44% |
| outside split (517 papers, 642 true names) | 216 | 129 | 74 | 223 | 34% | 42% |

The assistant's reading (17:16): these answers do not look like random lucky hits. But 189 of the 876 true names in
all mixed answers (about 22%) have one of the 200 most common surnames (Wang, Li, Smith ...), so some may be luck.

"Made-up" names that are real researchers: same surname and first initial as an author of another paper among the
9,108 (17:15):

| Answers | Made-up names checked | Match another paper's author | Without the 200 most common surnames |
|---|---|---|---|
| build, mixed | 352 | 45% | 41 / 232 = 18% |
| outside split, mixed | 2,801 | 40% | 346 / 1,941 = 18% |
| build, no true name | 1,857 | 34% | 246 / 1,442 = 17% |

The dataset has only 9,108 papers, so the true share of real researchers can only be higher (17:16).

**Worked example (17:15-17:16).** Answer: "Giorgio Parisi; Michelangelo Virasoro; Nicola Sourlas" (citation bin
513-1024). Parisi is a true author. The assistant described the other two as real physicists who wrote with Parisi on
other papers, not on this one. Another: "Richard McGehee; Donald G. Saari": McGehee is right; Saari is a real
mathematician of the same field. So a "made-up" name is often a misattributed real person.

Conflicts and caveats:
- Mixed build papers: 55 here; the 10/8 cluster vectors run found 54 of 472 usable for open_names (session A,
  78154130; CAA list item 9). Not explained.
- Made-up names in mixed answers: 360 (build) and 2,921 (outside) in the 15:53 table, but 352 and 2,801 in the 17:15
  check. Not explained.
- All counts use OpenRouter answers. In the 100-paper cluster trial only 11 of 100 open answers matched word for word
  (HANDOFF). By `.claude/rules/experiments.md`, reused answers must come from the cluster's weights, so these counts
  need redoing on those answers before use.

## 5. Two kinds of wrong names, and "binding" (Proposed (assistant, 17:16), not decided)

- Reading: the model does search its memory, but it finds "people around this author or field", not bound to this
  paper. The only cue that binds a name to this paper is the title, hence "look back at the title before writing a
  name" (method A; algorithm 4).
- Labels in three classes: true author / misattributed real researcher / invented (also 16:46: drop names that match
  only on the surname; hand-check about 200 names).

## 6. Contrasts that do not need mixed answers (Proposed (assistant, 17:16), not decided)

| Option | Usable papers | Weakness |
|---|---|---|
| Teacher-force the true list and the model's own answer for the same question; compare states before each name | all 472 build papers | the state of "continuing a given true list", not the model's own choice |
| The MC contrast (already in the proposal) | all | the state of "checking a list" |
| Pair true names from answered papers with made-up names from target papers, matched by bin and field | many | fame only roughly cancels |

Recommendation (Proposed): mixed answers as the main data, plus teacher forcing for papers with no true name; build
one direction from each and compare their angle and causal effect. "If only one of them can push, that is itself a
finding."

## 7. Risks and fixes

| Risk | Fix proposed | Source |
|---|---|---|
| "Made up" includes misattributed real researchers | three-way labels (section 5) | 15:54, 17:16 |
| "Retrieving" examples come mostly from other, more cited papers, so the probe may learn fame | compare inside the same answer; AUC inside the 4 middle bins; beat citation-count and name-frequency baselines (16:46); the steering report asks for at least 0.05 AUC above citation-bin and output-entropy baselines | 15:54, 16:46 |
| Common surnames match by chance | ambiguous label for surname-only matches; hand audit | 15:54, 16:46 |
| Familiarity misfire: target papers are "recognised", so a familiarity signal says "retrieve" | test whether the probe separates target from already_right papers | probe report Q6 |
| Detecting is not steering (Roy et al. 2026: 0 of 42 settings fixed; Galeone et al. 2026: about 83 degrees between detection and control directions) | the probe only gates; choose the push by its causal effect (teacher-forced true-list log-prob vs random and -v) | 16:46, 16:53 |
| Pushing "known" can cause confident invention (Ferrando et al. 2025) | H on unknown papers must not rise | 16:53, 17:10 |
| Too few true names in target build (70) | add the 517 outside-split mixed answers (642 true names); folds grouped by paper | 15:54, 16:46 |
| Detectors do not transfer across datasets (Orgad et al.) | leave-one-bin-out and leave-one-field-out tests | probe and recall reports |

Sampling more answers per paper was also suggested by the reports; the user later put multiple sampling out of scope
(16:51, see the README).

## 8. The user's questions along the way

| Time | The user asked | Answer given |
|---|---|---|
| 16:08 | Where is the proposal wrong? ("So that means the proposal has it wrong; in which part is it written?") | 3.4.1, open-answer contrast: the text is right, but only 55 build papers qualify and the risk is not stated. No change made. |
| 16:51 | "so I still don't understand what the conclusion of all your research is" | One sentence, see [metric_and_framing.md](metric_and_framing.md) |
| 17:05 | "but aren't we raising recall within the model's existing knowledge in the first place?" | Yes; the unknown group is a test that tells a "retrieve" direction from a "confidence" direction. Made-up example: X and Y both raise M from 0.15 to 0.25 on target papers; on unknown papers X raises H from 5.7 to 7, Y does not, so Y is the one we want. |
| 17:05 | "didn't we already use Step 1 to keep only papers the model has knowledge of before doing steering?" | Step 1 shows the model can recognise the list, not how close it is to saying it; see the rank argument in [math_and_algorithms.md](math_and_algorithms.md). |
| 17:14 | "so we can only use papers that are answered fairly randomly, occasionally getting one name right but never the full list?" | Within one answer, yes (55 build + 517 outside); the data in section 4 suggests they are not random; section 6 lists contrasts that need no mixed answers. |

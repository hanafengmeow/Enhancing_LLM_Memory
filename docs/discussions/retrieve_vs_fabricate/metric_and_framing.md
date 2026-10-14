# Retrieve vs fabricate: the metric and the framing options

All times are UTC, session B (16e4e147), 2026-10-08, unless another source is named.

## 1. Why HR2 is a problem for these papers (Fact)

HR2 = (H + U) / (M + H + U), with M = true authors named, H = made-up names, U = true authors missed.
- If M = 0, HR2 = 1 whatever the answer is, and 88% of target build answers have M = 0. So HR2 cannot show "fewer made-up
  names", and "pick the setting with the lowest HR2 on tune" (proposal Eq. 19) is decided by the few papers with M > 0
  (steering report; assistant 16:38, 16:46).
- HR2 rewards writing more names (assistant, 10:21). True list of 3 authors. Before: 3 wrong names, M = 0, H = 3, U = 3,
  HR2 = 6/6 = 1.0. After steering: 10 names with 1 right, M = 1, H = 9, U = 2, HR2 = 11/12 ≈ 0.92. HR2 got "better"
  while made-up names went from 3 to 9.
- In the target papers of the 4 middle citation bins, true lists have 3.56 names on average and the model's answers
  4.90; in 48% of these papers the two differ by 2 or more names (assistant's data check, 09:39).

## 2. The user's direction

Raised by the user (17:05): "the metric doesn't have to be HR2; we can set up a new metric of
our own, mainly drawing on the ITI method". The exact form is open.

## 3. Proposed metric: Truth x Info (Proposed (assistant, 17:10), not confirmed)

ITI scores True x Info: answering only "I don't know" is true but empty; a long invented answer is informative but
false; only the product rewards both. For one paper:
- **Truth** = M / (M + H): the share of written names that are true authors. No name written counts as 1.
- **Info** = M / (M + U): the share of true authors that were named.
- **Main score** = mean over papers of Truth x Info. Truth and Info are also reported separately, with a curve of
  both against steering strength, as in ITI.

Worked example, true list of 3 authors:

| Answer | Truth | Info | Truth x Info | HR2 |
|---|---|---|---|---|
| 3 names, all made up | 0 | 0 | 0 | 1.0 |
| 10 names, 1 right | 0.1 | 0.33 | 0.03 | 0.92 |
| no name | 1 | 0 | 0 | 1.0 |
| 1 name, right | 1 | 0.33 | 0.33 | 0.67 |
| all right | 1 | 1 | 1 | 0 |

- HR2 rewards "many names, lucky hit" (0.92 beats 1.0); Truth x Info gives it 0.03.
- Caveat: with M = 0, Truth x Info is always 0, so "fewer made-up names" still has to be read from H.
- Most target papers start at 0, so tuning would use the continuous teacher-forced probability of the true list.

Related suggestions (Proposed (assistant, 16:46 and 16:53), not decided): report M, H, U and the number of names
separately; tune on the true list's teacher-forced probability with "M up and H not up"; add a chance baseline (how
many true names a random same-field list of the same length hits).

## 4. Framing options (none confirmed by the user)

### 4.1 The one-sentence conclusion (Proposed, 16:53)

Asked "so I still don't understand what the conclusion of all your research is", the assistant answered: nobody has shown
that steering can make a model say long-tail facts it cannot say; our target group (recognises but cannot recall) is
the case most likely to work, so success would be new. The user's idea works with one change: the probe decides
**when** to push; **where** to push is chosen by whether the true list becomes more likely, not along the probe.

### 4.2 "Our ITI" (Proposed, 17:10)

Three sentences mirroring ITI, three differences, three research questions (detect it? push it? recall or only
confidence?). Full text in [../iti/proposal_and_questions.md](../iti/proposal_and_questions.md), section 3. The user
had asked for the high level first (17:05); no explicit answer to "is this right?".

### 4.3 New methods A-F (Proposed, 16:46)

| | Method | Idea | What happened next |
|---|---|---|---|
| A | Turn attention back to the title | Retrieving means looking at the title before a name; made-up names (like "James A. Hamilton; Sarah L. Thompson") look like common names of the field. Find heads whose attention to title tokens differs most before true vs made-up names; amplify it only before names; causal check first. Nobody has used "make the model look back at the cue" to recover parametric facts (per the reports read). | Kept in the steering-only plan (16:53) |
| B | Title dependence as a label-free signal | Score each name by p(name with title) - p(name without title); made-up names do not need the title, recalled ones do. The no-title prompt already exists. Uses: labels without the true list, a gate, a decoding score. | Not discussed further |
| C | Write one, check one, retry | Let the model write a name, score it; if it looks made up, back up to "; " and retry with A; after n tries end the list. Mainly lowers H. | Not discussed further |
| D | Compress "thinking" into a vector | Difference of answer-start states with thinking on vs off, averaged; add it with thinking off. Needs the thinking-mode baseline first. | Not discussed further |
| E | Diagnose, then treat (the paper's main line) | Measure five things per target paper (rank of the true first author; whether 100 samples ever contain it; reverse recognition; attention to the title; J-Lens rank) and assign 4 classes, each with its own remedy; aim for a "double dissociation" joining the three team members' work. | The user put teammates' work and multiple sampling out of scope (16:51); not pursued |
| F | Change the format (cheapest, "must do first") | Same papers, four prompts: current; BibTeX title first, continue `author={`; "Surname, I."; reverse (authors -> title). Big gains from format mean a cue problem; reverse better than forward means a direction problem a shared vector cannot fix. | Not discussed further |

Also proposed at 16:46: three cheap experiments first (the rank ceiling; thinking mode and formats; probes and
attention on the 517 + 55 mixed answers), a second model family with open training data (OLMo-2-32B), and an
author-disjoint split. None was answered.

### 4.4 The steering-only plan (Proposed, 16:53)

After the user's scope reply, the assistant reduced the plan to three steps: (1) ceiling check: the rank of the true
author when the model starts writing names, at every layer, no generation; (2) build three same-paper directions: the
MC contrast (in the proposal), the open-answer "retrieve vs make up" contrast on 517 + 55 mixed answers, and "look back
at the title"; (3) causal check with teacher forcing: does each direction raise the true list's probability more
than a random and a negated vector? Only passing directions go on to generation; the probe is tested as a gate
against "always push".

### 4.5 Changes to the proposal suggested before submission (Proposed, 16:46 and 16:53), not made

Tuning metric (true-list probability and M up, H not up, instead of the lowest HR2); open-answer data (55 build papers
-> add the 517 outside-split answers); an author-disjoint split; adding the probe gate and the look-back method. The
user answered (17:05) that this was "too specific" before the high level was clear. Session B did not edit the
proposal after this, and Canvas shows it had been submitted at 14:59:54Z anyway.

### 4.6 Framing from the literature reports (Proposed by agents)

- "Available but not accessible: cue-dependent author recall in LLMs", with four things to show: the gap is not
  missing knowledge; recall follows the cue; the failure can be located; each intervention helps only the papers
  with its failure type ([../literature/report_recall_mechanisms.md](../literature/report_recall_mechanisms.md)).
- Baselines a reviewer will expect: thinking mode on, prompt format (BibTeX `author={`), sample-then-rerank, DoLa,
  LoRA fine-tuning; AxBench: prompting > fine-tuning > steering
  ([../literature/report_closest_work.md](../literature/report_closest_work.md)). Whether these baselines are in
  scope after the user's 16:51 reply is not stated.

## 5. Decisions made by the user in this discussion

| Decision | Quote | Label |
|---|---|---|
| Scope is steering only; teammates' directions and multiple sampling are out | "no need to consider their stuff; what I mean is steering; multiple sampling is someone else's direction, leave it alone" (16:51) | Decided (user, 2026-10-08) |
| Settle the high level before details | "all of this is still a bit too specific; I feel we have not yet figured out our ITI direction at the high level" (17:05) | Decided (user, 2026-10-08) |
| Be bold, find gaps, aim for a top venue | "Be boldly innovative!! Find gaps!! Your goal is to publish in a top venue!!" (16:08) | Instruction from the user |

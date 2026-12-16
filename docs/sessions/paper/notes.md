# paper: standing instructions

This session owns the course final report: the Overleaf project "Enhancing Memory of LLM - First Draft"
(https://www.overleaf.com/project/6acf18097ee758fe251923d8, sigconf.tex + references.bib), the paper deliverable of
the NEU capstone (Canvas course 261066). Started by the coordinator on 2026-10-30. Each line: the instruction, then
(date: source).

## Before writing
- Before writing anything: search the web for recent research-paper-writing skills, work out which data and which
  figures each part of the report needs, and list the questions the user must confirm; do not decide on my own
  ("不要自作主张") (2026-10-30: user, via the coordinator).
- Change nothing in Overleaf, the repo's docs or the skill folders until the user approves; then edit Overleaf one
  section at a time, at the user's pace (2026-10-30: user, via the coordinator).
- Before asking the user anything about content, check the sources that already answer it: the results deck
  "Capstone-Research result" (Google Slides 1jgHVAPlEy94u2kUxmH5vv_8N4vO_LdBlTTrrPSiFWCw, hana's slides 1-12 of
  10-26: framing, test numbers with HR2, the tune-choice caveat, next steps), the local decks
  (Capstone/slides/oct26/, ELM_TrainningData/slides_2026-10-19/ and _26/), and the CAA session caa-next; ask only
  what none of them settles (2026-10-31: user, "你去和 caa session 核对", "你甚至可以核对下 slide").
- Install no skill until the user picks one; reject any that commits or pushes on its own, tells Claude not to ask
  the user, sends files or keys outside, makes paid API calls or writes outside the project (2026-10-30: working.md).

## Content
- Never touch text other people wrote in the report: only add or change hana's own sections (Introduction,
  2.1, Methods/Results: Activation Steering, and new sections this session adds) (2026-12-15: user, emphatic).
- Never name a person in the report text and never label a result as someone's: other people's sections are
  left alone; when the text uses a result that another author wrote up, it refers to that section by number.
  A result no section of the report holds yet is left out (2026-12-15: user).
- The report now lives in the new Overleaf project 6b21cd5d5c8c4294d646721d (ACM sigconf since 2026-12-16, user);
  Hana's parts are sections 5.1, 5.4, 5.5 and 5.7 of sections/05_interventions.tex. Do not save a PDF for the user
  after every change; check compiles in the scratchpad only (2026-12-16: user).
- 2026-12-15 report round (user): write into the existing course report; the CAA Methods and Results sections
  stay as they are; new content is added after them.
- Zhiqi's and Minyan's sections keep their own wording and are never improved; gen-select results belong to Minyan's
  section, not ours (2026-10-13: user; 2026-10-30: coordinator).
- Update only what has been done. What the proposal planned and we have not done (ITI, BiPO, the open-answer
  contrast, -v, prompting baselines) stays as written for now; 2.1's last paragraph is not changed for now
  (2026-10-31: user).
- This round writes only what the assignment asks to update (Deliverable 4: the report's current state with
  methods and results); the Introduction is not changed (2026-10-31: user). Canvas 261066, assignment 3273391:
  unsubmitted on hana's account on 2026-10-31, no lock date, not a group assignment.
- Lead with HR2 (the prior work's measure) and write as many of our results as possible, with figures and
  tables (2026-10-31: user). Leave the assignment's submission state to the user; wait for Overleaf (user).
- Names in all report text (user, 2026-11-30, docs/decisions.md c52f7772; replaces the 2026-11-18 line): M/(M+U)
  is "Coverage", always next to H (made-up names); 1 - HR2 is "Jaccard" (the prior work's "recall accuracy");
  "recall" only for the task (open recall vs recognition) or when quoting the prior work. Finished runs and column
  names unchanged. List every place to Hana and wait for her yes before editing Overleaf.
- Never present a positive steering result: the CAA test is within noise (2026-10-30: coordinator).
- observations/ (root folder, commit 5bf225a) is the shared log of objective observations from the data, each
  with its numbers and source file: read it for facts, never write in it; every number taken from it is still
  traced to its run file by paper-check before it goes into Overleaf (2026-11-01: user, via the coordinator).
- Every number is read from the run files, with its run path, never from memory (2026-10-30: coordinator).
- The report is in English; replies to the user are in Chinese and follow communication.md (2026-10-30: coordinator).
- The prior work is named "Dreaming Up Authors"; HR2 = (H + U) / (M + H + U) as the prior work defines it
  (2026-10-26: user, figures.md and results notes).
- Figures are drawn by the results session (results-present), requested through the coordinator (2026-10-30: coordinator).
- Write no code, configs or cluster jobs (2026-10-30: coordinator).

## Reporting
- Answer the user in this session; report to the coordinator only the outcome, in one line (2026-10-30: coordinator).

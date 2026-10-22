# Writing: D3 and the submitted proposal

## 1. D3: Introduction + Related Work (Fact)

| Item | Value | Source |
|---|---|---|
| Canvas name | "Deliverable 3: Introduction & Related Work sections" (course 261066) | Canvas API, session D (58531d5f), 2026-10-08 15:19 UTC |
| Due | 2026-10-15T06:59:00Z = **Wed 10/14, 23:59 Seattle time** | same |
| What to hand in (syllabus) | "First version of the report's Introduction and Related Work sections (PDF)" | Team Tracker milestone text, session D |
| State | "unsubmitted" at that check; no later submission appears in the sources | same |

Date conflicts: the proposal's timeline puts the "Introduction and related work" milestone in the week of 10/19; the
syllabus wording looked like 10/21 (session D); Canvas says 10/14. Canvas wins.

**Where D3 is written (Decided (user, 2026-10-13, session 4bf51483)).** The report draft lives in the Overleaf
project "Enhancing Memory of LLM - First Draft" (https://www.overleaf.com/project/6acf18097ee758fe251923d8), a copy
of the proposal project. The user's rules for it: keep only the title and the names; Introduction and Related Work
cover the whole team; wherever the text is about Zhiqi's or Minyan's work, use their own wording and do not improve
it; hana's parts follow the latest discussion (steering only, the research goal in docs/decisions.md 2026-10-13).
State on 2026-10-13 (assistant): `sigconf.tex` = title and authors unchanged, a new Introduction (team scope,
"Our contributions are ... (TBD)"), Related Work 2.1 rewritten by hana's rules, 2.2-2.5 copied byte for byte from the
proposal (checked by SHA-256). 2.1 was then expanded with the papers from the later discussions
(docs/references/README.md, docs/discussions/iti/, the literature reports): 24 new references in total in
`references.bib` (each checked on its arXiv page; venues from NeurIPS, ICML listings, ACL Anthology; Adebayo 2018's
venue from memory). Compiles with 0 errors; the text runs to about 2.6 pages. 2.5 (Minyan) still cites the deleted
Section 3.3 (`\ref{sec:recognition}`, shown as "Section ??"); the user said to leave it (2026-10-13).

Citations: the user said checking can wait (session C, 2026-10-12: "this need not be so urgent? getting it done first is not a bad idea either"); the assistant
offered to check the few D3 citations by hand when needed. Warnings, mostly BibTeX "missing pages or publisher":
41 (B, 06:08) and 58 (B, 06:39); later that morning the Overleaf log showed 64-65 warnings of all kinds. The .bib
entries were not checked one by one against DBLP (B, 06:03: the assistant stopped checking to start writing).

## 2. The submitted proposal (Fact)

- Overleaf project "Project Proposal", file `sigconf.tex` (acmart, `sigconf,nonacm`):
  https://www.overleaf.com/project/6abc4989d54da187b603100e
- Submitted on Canvas at 2026-10-08T14:59:54Z; the D2 due time was 2026-10-08T06:59Z (Canvas). PDF:
  `~/Downloads/Project_Proposal.pdf`, 12 pages. Last compile seen (B, 10:35): 0 errors, no undefined references.
- Owners: 1 Introduction (hana); 2.1 Activation Steering Methods (hana); 2.2-2.4 (Zhiqi); 2.5 Sampling, Selection,
  and Recognition Tests (teammate); 3.1, 3.2, 3.4 (hana); 3.3 and 3.6 (Minyan); 3.5 J-Lens (Zhiqi); 4 Execution
  Timeline with a three-person Gantt chart (Figure 1; hana's rows and the frame by the assistant, Minyan's rows from
  her comments, Zhiqi's rows drafted by the assistant).

## 3. Leftovers in the proposal (all open)

| # | Item | Details | Source |
|---|---|---|---|
| 1 | Zhiqi's Gantt rows | Drafted by the assistant from the 10/5 team plan; rough dates: Set up J-Lens and R-Lens on Qwen3 (10/5-10/19); Baseline accessibility check; token positions (10/19-11/2); Readout of steered runs; direction alignment (11/2-11/16); Multi-token names; rescued vs. failed papers (11/16-11/30). Zhiqi has to confirm. | B 10:21, 10:35 |
| 2 | `\authornote` | Zhiqi's and Minyan's names carry ∗ (`\authornotemark[1]`) with no note text; still so in the submitted PDF. Options given: add `\authornote{Equal contribution.}` or remove the two marks. | B 05:43, 10:00 |
| 3 | City | The affiliations have no city; acmart warns "No city present". The assistant asked whether all three are on the Seattle campus. | B 04:54 |
| 4 | Citations for weighted mean and median | None; the assistant found no source and called them our own design. | B 06:51, 07:04 |
| 5 | `\newpage` before Section 4 | Keeps the Gantt chart and Section 4 together on page 11 but leaves about 15 empty lines at the bottom of page 10's right column. Deleting it removes the gap; the figure then falls between the references. | B 10:35 |
| 6 | Zhiqi's wide equation | The Persistence_K formula in 3.5.5 sticks out of the column (about 50pt; 50.25pt in the log). Suggested rewrite as a sentence: "we record Persistence_K(a), the length of the longest run of consecutive layers in which r_L(a) ≤ K". Needs the user's OK because it is Zhiqi's part. | B 09:35 |
| 7 | Template example files | Still in the project; the assistant listed which can go and waits for an explicit "delete". | B 04:54 |
| 8 | Title | "Enhancing Memory of LLMs" is the project name; a more specific title was offered. | B 04:54 |
| 9 | Steering flowchart | Asked whether to add one (contrast -> vector -> add -> evaluate); no answer. | B 09:35 |
| 10 | Outdated facts in 3.4.5 | "one NVIDIA H200 GPU with 141 GB" and "interactive sessions on the cluster last at most two hours": docs/cluster_explorer.md says 143 GB and batch jobs on partition `gpu` up to 8 h. | proposal; docs/cluster_explorer.md |
| 11 | Teammates' wording about our steering | Minyan's 3.3 says "all three method families are built, tuned, and evaluated with its labels" (ours come from our baseline knowledge check); Zhiqi uses "Step 1 recognition filter" and "Tune split" / "Test split", names the paper never defines. The user decided our parts stay as they are; changing theirs is for them. | B 07:45-08:59 |

## 4. Writing decisions the user made for the proposal (Decided (user, 2026-10-08), session B)

| Decision | Quote or wording |
|---|---|
| Edit only `sigconf.tex`, never Minyan's `main_minyanxu.tex` | "leave that file alone for now; focus only on the one I asked you to open" (05:47) |
| Introduction: no example paper, no 36% no-title limitation, no own preliminary results; "knowledge is stored" as a short paragraph that states cited conclusions; nothing that is not in the prior paper's main text; RQs from a real understanding of the research, not copied from slides | replies at 05:55; "don't write anything that is not in the main text of that paper" |
| Slides are not a source; use the discussion records and code | "how many times do I have to say it: ignore the slides" (09:11) |
| 3.4: each method under its own subheading; detailed, with the +/- table | 06:42, 06:58 |
| No implementation details; no Step 1 results | "don't bother with this" (09:38) |
| Add -v; no cross-paper baseline vector | "then add it" (09:11); "no need" (09:20) |
| Step 1.5 is not named: the harder co-author lures go into the knowledge check, the list log-probability into BiPO | 09:11 |
| Do not change hana's parts to fit teammates' sections | 07:58 |
| Fix everything the reviewer pass found | "change everything" (09:43) |
| Change the proposal, not the code | "change the proposal" (10:23) |

Whether these carry over to D3 is not stated.

## 5. Proposal vs code

The ~30 places where the proposal and the code differ are listed in
[../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md) (written by the CAA session; not
copied here).

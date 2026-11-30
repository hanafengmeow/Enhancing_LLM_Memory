# Discussions: topics under discussion now or parked for later, one folder per topic

**Current focus:** [caa/](caa/). The first CAA experiment is being redesigned from scratch (decided by the user,
2026-10-13; see [../decisions.md](../decisions.md)). That folder is written by the CAA session. Everything else is
parked here, organised by topic, so it can be picked up later without re-reading old chats.

Current decisions live in [../decisions.md](../decisions.md); the state of the work and the next steps live in
HANDOFF.md. This folder keeps what was discussed around them: ideas, plans, open questions, and who said what.

## Topics

| Topic | Status (2026-10-13) | Folder |
|---|---|---|
| CAA redesign | Current focus. Plan v3 (steering only) proposed on 2026-10-13, waiting for the user's OK; plan v2 withdrawn (it drifted toward measuring recognition); the list of 30 places where the submitted proposal and the code differ. | [caa/](caa/) |
| Analysis | The plan of what is analysed in each run (open answers, multiple choice, later steering), with each conclusion under its entry (user, 2026-10-15); code in src/elm/stages/analysis/. | [analysis/](analysis/) |
| ITI | Not deprioritised (user, 2026-10-13); parked while the CAA experiment is redesigned; no code yet. | [iti/](iti/) |
| Retrieve vs fabricate | The user's idea (2026-10-08): probe whether the model is making a name up or retrieving it, then steer on that. The design, a new metric and four algorithms were only proposed; nothing run. | [retrieve_vs_fabricate/](retrieve_vs_fabricate/) |
| BiPO | Promised in the submitted proposal (3.4.4); no code; parked. Settle per-token vs whole-list log-probability first. | [bipo/](bipo/) |
| Literature | Four agent reports of 2026-10-08, copied in full, with a one-line index. | [literature/](literature/) |
| Writing | D3 (Introduction + Related Work PDF) due Wed 10/14 23:59 Seattle time; where to write it is not decided. Proposal leftovers; Google Doc fixes. | [writing/](writing/) |
| Research skills | Review of popular research skills done 2026-10-11; nothing installed; a research-method advisor skill waits for 3 answers. | [research_skills/](research_skills/) |
| Admin | Three small open items: cluster password, the email to Research Computing, OpenAlex for co-author lists. | [admin/](admin/) |
| Method | Created 2026-10-21: the method paper beyond v3 (the user's goal); one proposal, not decided; the record of that day's discussion; a checked literature list. | [method/](method/) |
| Codex | Created 2026-10-19, simplified 2026-10-20 (user): where Claude and Codex exchange ideas, code/ and design/, one file per message; Claude writes only when the user asks. | [codex/](codex/) |
| Code review | Created 2026-10-27: the review process for every new code change (decided, user, 2026-10-27), 14 failure modes of AI-written code with this repo's hits, and the sources read on 2026-10-26; the procedure is in .claude/skills/review-change/. | [code_review/](code_review/) |
| Gemini audit & handoff | Created 2026-11-30: independent read-only audit of repo history, `jlens-authorship-recall` (`bcf7ca9`), bug fixes (`AC-1`, `PE-3`, `SC-1`, `PR-1`), tonight's `starts_choice` checklist, and two-paper roadmap. | [gemini/](gemini/) |

## Conventions

- One folder per topic. Its README.md comes first: line 1 = the folder's purpose, then **Status**, then a table of
  files. Notes go in other files of the folder, each under about 200 lines.
- Notes are in simple English: short sentences, tables where they help, one worked example where it helps.
- Every item says where it came from (session id and date, time in UTC as in the transcripts; Seattle time = UTC-7
  in October) and what state it is in:

| Label | Meaning |
|---|---|
| Decided (user, date) | The user said yes or gave the instruction. |
| Proposed (assistant, date), not decided | The assistant suggested it; the user has not answered, or moved on. |
| Raised by the user (date) | The user's own idea or question, not yet turned into a decision. |
| Fact (source) | A number, date, file or quote that was read or measured. "Inferred" marks a guess. |

- Numbers are copied exactly from the sources. When two sources disagree, the note says so ("Conflict").
- A new topic gets a new folder with the same layout and a row in the table above. When something is decided, the
  decision goes to docs/decisions.md and the folder keeps the discussion (`.claude/rules/docs.md`).

## Sources used for the parked topics (archived on 2026-10-13)

| Short name | Session id | Dates (UTC) | What it covered |
|---|---|---|---|
| A | 78154130-f0a6-4504-84b8-126bbd9f50a2 | 2026-10-07 to 10-08 | Reorganisation, cluster, first CAA runs and layer screens, the Google Doc Oct8 update |
| B | 16e4e147-e591-4b80-8f51-a539d7bd1328 | 2026-10-08 | The Overleaf proposal; ITI; the retrieve-vs-fabricate idea; literature agents; math; algorithms |
| C | 31484938-6713-4867-9bbe-64a975798e50 | 2026-10-11 to 10-12 | Review of research skills from GitHub; the advisor-skill idea |
| D | 58531d5f-8319-4382-bb78-6bc950829c35 | 2026-10-08 | The Team Tracker Google Doc |
| main | c133bf88-397b-416c-b7ad-bc67e1a37be5 | 2026-09-29 to 10-07 (and later) | The main earlier session; decisions of 10/5-10/7 |

Full transcripts: `~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/<session id>.jsonl`
(large; search them, do not read them whole). The submitted proposal: `~/Downloads/Project_Proposal.pdf`.

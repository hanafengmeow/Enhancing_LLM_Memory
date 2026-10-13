# Writing: the Team Tracker Google Doc (for the advisor)

Doc: "Enhancing LLM Memory Team Tracker",
https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI (also in HANDOFF, Links). Tabs:
Team Tracker (`t.0`); Hana -> Oct 1 (a sub-tab); Oct8 (`t.tpw5f9oqa4vr`).

Why a Google Doc: "老师不用 lark" (the advisor does not use Lark), so the tracker moved from Lark (session D,
58531d5f, 2026-10-08 15:10 UTC). Decided (user, 2026-10-08).

## 1. Oct8 tab: the update of 2026-10-08 (three open issues)

Written by the assistant in session A (78154130) on 2026-10-08, 17:17-17:27 UTC, at the user's request: "Oct 8: first
CAA steering test on Qwen3-32B (layer screen)". Parts: Goal; Data (9,108 papers, the three "knows but cannot say"
rules, bins 257-4,096, split table); Method (how the vector is built and tested, and why log p: about 25 minutes vs
about 18 hours); a parameter table with a "why" column; Results; Conclusion (4 points); Next steps (proposed).

| # | Issue | What was proposed | State |
|---|---|---|---|
| 1 | log p (teacher-forced probability of the true list) is presented as the main score; this may mislead the advisor | Add one sentence: log p was only a fast score for choosing layers; the main metrics are still HR2 and exact match on generated answers, measured in the next step | Proposed (assistant, 17:31), not answered |
| 2 | firstlook is missing | The user had said to leave out "the run that used B, not CAA". But firstlook used CAA (one_swap_mean) plus random0, and it was the only HR2 result of the day: HR2 0.993 -> at best 0.982, random vectors changed about as much. Proposed adding it. | Proposed (assistant, 17:31), not answered |
| 3 | A line under the results table that the assistant did not write: `file:///Users/hanafeng/Downloads/qwen3_32b_layer_screen_alpha_1_4_8_32.h…` | Such a link opens only on the user's laptop; the advisor cannot open it. Offered to make a PNG for the user to drag into the doc. | Proposed (assistant, 17:27), not answered |

Since then: on 2026-10-13 the user declared the 10/8 cluster runs only a test of the cluster, not used
(docs/decisions.md). No source says the Oct8 tab was changed after that.

How updates for the advisor should be written: Decided (user, 2026-10-08 17:17, session A): fast; simple English that
people understand easily; say clearly which data was used and how it was chosen, every parameter and why it has that
value; conclusions and analysis; not too complex; tables where they help.

## 2. Team Tracker tab: cleanup items

Copied from the first page of the Lark tracker without its Plan/Gantt part (session D, 2026-10-08 15:10-15:32 UTC).

| Item | Details | State |
|---|---|---|
| Team Working Agreement | The 8-item section, and the emoji in front of Meeting Notes, were deleted at 8:16 local time with the user's account, before the assistant's edits (version history). The assistant treated this as intentional, did not restore them, and asked the user to confirm. | Not answered |
| Empty bullet | Under "Weekly Update Doc" one empty bullet is left (its text was removed). Can be deleted. | Open |
| Invisible empty header | A mis-click entered header editing; the export shows an empty page header. Harmless, but could be removed. | Open |
| Other removed parts | The intro text, Project Overview, the Kickoff row of the Meeting Log and the Meeting Notes section are gone; the assistant thought the user was removing template content (inferred) and left it. | Not confirmed |
| Milestones table | Course deadlines from the syllabus and Canvas (Canvas wins when they differ). D4 and later dates come from the syllabus, which calls its schedule "sample, subject to change". Key dates are also in HANDOFF (Links). | Done 2026-10-08 |
| Lark side | A mis-click added an empty child row under Meeting Log #01 in Lark; it was undone (back to 5 records), but the Lark page shows "Modified Today". | Done; for information |
| Unanswered question | The user sent the path `Enhancing_LLM_Memory/`; the assistant asked what she wanted done with it. | Not answered |

Formatting: Decided (user, 2026-10-08 15:28, session D): "所有标题都小一号 然后不要有 emoji" (all headings one size
smaller, no emoji). Applied: title 23pt -> 18pt, section headings 17pt -> 14pt, emoji removed.

## 3. Hana -> Oct 1 tab

The Lark note "Capstone Note Personal Sep27 Ver.01" (862 words: Questions, Dataset Go Through, Steering Plan v1,
Related Paper: BiPO) was copied here on 2026-10-08 (session D, 15:41 UTC), same heading levels and font sizes, no
emoji. Left out: an empty 5th item under Questions. Unfinished sentences and spellings were kept as in Lark.

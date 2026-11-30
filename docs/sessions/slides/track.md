# slides: what was made, what is in progress

## Decks so far (made by other sessions before this one; for reference)
| Date | Deck | Made by | Where | Notes |
|---|---|---|---|---|
| 2026-10-05 | proposal slides (problem, RQs and approach, methods, Step 1, Step 2, timeline) | the main session of that time (c133bf88) | Capstone/slides/Slide02_Problem.pptx ... Slide07_Timeline.pptx (outside git) | the user's own template, first page hers |
| 2026-10-19 | results slides (layer curves, aggregations, bins, layer-24 points) | the MLflow session (479f419b) | Google Slides "Capstone-Research result" 1jgHVAPlEy94u2kUxmH5vv_8N4vO_LdBlTTrrPSiFWCw; figures ELM_TrainningData/slides_2026-10-19/ | made, not presented to the advisor (doc-slides notes, 2026-10-22) |
| 2026-10-26 | Update 1: Hana's slides 1-12 (data and HR2 vs the prior work; method; tune layer curve; tune vs test; papers changed vs 21 controls; takeaways; backup) | results / results-present (dfbcec4a) | same Google Slides deck; builder ELM_TrainningData/slides_2026-10-26/make_deck.py, hana_update1_2026-10-26.pptx | the 10/26 template (tpl_helpers.py) comes from here |
| 2026-11-16 | Update 2: gen-select pages 01-08, then BiPO's pages | gen-select (9f90a21f) and bipo (230bd81d) | team Google Slides 1isYYXw_hyN8X5nz_BIWzC2Iwgp1_aDkne06kfffHTR8; gen-select's scripts in the side-session notes folder, gen-select_scratch_scripts/gslides/ | gen-select page 6 redrawn as paired differences on 2026-11-25; temporary Drive files "gen-select page 2 figures", "gen-select pages 3-8", "gen-select pages 3-8 v2" left for the user to delete |
| 2026-11-25 | the deck the user named as the last report | not known | Google Slides 13VfLDpmJh2GljInpQFwMWdoBYo4XOaVQ1gNYM4cVV1M | not read here yet |

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-11-30 | the guide: every slide and figure rule from all sessions, with sources and the conflicts settled | docs/sessions/slides/notes.md | approved by the user 2026-11-30 (all ten conflicts; C9 changed to Claude in Chrome) |
| 2026-11-30 | Update 3 deck (talk of 11-30, 10-12 min, guests Profs. Maxwell and Pang): slide 1 cover and slide 2 background, from the user's outline; the figure is Dreaming Up Authors' Fig. 6 cropped from its PDF (no earlier slide had it) | Google Slides 1iO_-ESumvLVNIXt0GbXS9qs-fIUKKaNo05xMyFN7r0Y; builder ELM_TrainningData/slides_2026-11-30/make_deck.py | slide 2 redone after the user's edits (no setup box, no worked example, larger figure, the prior work's conclusion; her title size and position kept); in the deck; temp Drive files "update3 pages 1-2 (temp, slides session)", "... v2" to "... v6" left for the user to delete |

## In progress / waits for the user
- Update 3 deck: slides 1-5 in the deck (3 plan, Hana; 4 multiple choice, Minyan; 5 inside the model, Zhiqi, with Zhiqi's Update 1 figure "Knowing the paper shows up only at the end"); the next slides wait for the user's outline. Slide 4 redone (2026-11-30): grouped bars of chance-corrected accuracy, all nine values checked against Minyan's repo dd5993120-creator/cs7980, data/outputs/g4_bf16/analysis/session3_summary.md (L0, L4r, L4 rows); slide 5's cosine 0.65 is the outline's number, not found in any file here; 64.6/40.6/35.8/14.7% match Minyan's Update 2 slide (65/41/36/15%), slide 5's 1,127, 75.1%, +0.106, +0.056 match Zhiqi's repo read (side-session notes, zhiqi_repo_read_2026-11-25.md, row 23). Builder: ELM_TrainningData/slides_2026-11-30/make_deck.py (update3_p01-05.pptx).

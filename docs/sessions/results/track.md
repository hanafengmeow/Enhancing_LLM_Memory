# results: what was made, what is in progress

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-26 | Hana's part of Update 1 (course presentation of 10/26): 6 slides (data + HR2 vs the prior work; method; tune layer curve at 2x; tune vs test; rescued and lost papers vs 21 controls; takeaways) + 3 backup (all strengths; every group; citation bins) | ELM_TrainningData/slides_2026-10-26/hana_update1_2026-10-26.pptx (outside git; scripts and figures there; make_deck.py builds it) | given to the user to import into the team's Google Slides |
| 2026-10-26 | evaluate run of the CAA test: per-bin intervals, rescues by match level, figures | data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24 (65bea8b) | done |
| 2026-10-26 | E5 look 13: both tune runs as one look, 16 layers x 6 strengths, with HR2 (the cut-off settings of layer 36 in the A100 run left out) | data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16 | done |
| 2026-10-27 | the code review's findings on my range 7bc4cb0..329a8d3 fixed (AC-3/4/5/6a/7/8/9/10, CL-2..6) | 974c10c, figures redrawn 936d68e; re-verified 12 fixed; its 7 new P3 (R1-R7) fixed in de25fcb, sent as cf7df5c..de25fcb | waiting for its re-verification |
| 2026-10-26 | rules: .claude/rules/figures.md, ColorBrewer palettes in common/plots.py, the advisor's guidance in the meeting-report skill | repo | done |
| 2026-10-27 | evaluate figures: review fixes AC-2, SE-3, AC-11, AC-6b (assigned by the coordinator) | 997979c + words label 78cb4a0, figures redrawn; range 0be2de6..HEAD sent to code-review | waiting for its re-verification |
| 2026-10-31 | figures F0-F12 for the Deliverable 4 report (paper session's requests): pipeline, Step 1 HR2 vs the prior work, tune layer curves of HR2 and M (s = 2, 8), heatmap vector minus controls (16 layers x 6 strengths), layer 24 by strength, vector cosines per layer, test HR2 and M per bin, tune vs test, papers changed vs 21 controls, recall-states AUC per layer and an example answer; one column (3.33 in), PDF and PNG, 9 pt | ELM_TrainningData/paper_figures_2026-10-31/ (outside git; make_figures.py draws all six from the runs' csv) | sent to the paper session |

## In progress
- Waiting for code-review's re-verification of 0be2de6..3bd01aa (R1-R8 re-verified fixed). The bin figures now name the setting in words (78cb4a0). Earlier: cf7df5c..de25fcb (de25fcb's message overstates the parent check: only R6's test fails on the parent; told code-review). Slide-only figures and the deck builder still in ELM_TrainningData/slides_2026-10-26/ (the plan to move them into run folders waits for the user).

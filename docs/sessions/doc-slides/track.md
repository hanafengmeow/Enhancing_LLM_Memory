# doc-slides: what was made, what is in progress

Team Google Doc (Team Tracker): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-14 | the Egypt example as a finding of the multiple choice | Doc, tab Hana > Oct 13 > MultiChoice | done |
| 2026-10-14 | the citation-bin table of the dataset | Doc, tab Hana > Oct 13 > DataSet Ground Truth | done |
| 2026-10-15 | meeting doc of 10/15: framework (5 sections) and section 1 (old vs new wrong options; the 4-order table of paper e1a3312c; pass rates by bin; labels and why a >= 3; letter and team preference by bin group; the pilot's vector sources a / b / c / d) | Doc, tab Hana > Oct 13 > Oct 15 | handed over on 10/15 to the main session, which added the steering results, notes on terms and charts (docs/meetings/2026-10-15_*.png) |
| 2026-10-22 | meeting doc of 10/22, written in full: words; 0 status; 1 what ran (incl. the CAA test 11298163 and the recall-states job, queued); 2.1-2.5 results (layer scan, layer 24 vs controls with 95% intervals, which papers changed, recalled papers' loss, neighbouring layers); 3 interpretation and hypotheses 1-2; 4 next experiments; 5 two questions. Three reviewers in 3 rounds (logic, concision, duplication); final text in the scratchpad review/oct22_final.md | Doc, tab Hana > Oct 22 | done except two figures: placeholders [figure: slide4_layer_curves.png] and [figure: slide7_aggregations.png] for the user to drag in (ELM_TrainningData/slides_2026-10-19/) |

## In progress
- 2026-10-22 04:20 EDT (user asked for a data check): the cluster has no new steering layer since 10-21 13:16 (the H200 run's
  shards were last written then; no task queued). Hugging Face held 286 objects of 10-20; missing were the H200 run's 4
  shards and the layer-26 look. Submitted the CPU backup job 11296792 (partition short, pending behind about 1,780 jobs):
  scripts/offsite/backup.py --runs the 4 shard refs and analysis/2026-10-21_qwen3-32b_steer-partial-full2_knr_h200-L26.
  To check: its log offsite-backup_11296792.log, then data/offsite.csv on main.
- Waiting for the user's next doc or slides.

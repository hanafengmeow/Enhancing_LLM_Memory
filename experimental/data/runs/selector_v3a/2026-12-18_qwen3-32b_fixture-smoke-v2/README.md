# 2026-12-18_qwen3-32b_fixture-smoke-v2

CPU fixture smoke run for Selector V3-A (A0-A6; no real-data fitting).

- schema_version: selector_v3_1
- feature_schema_hash: 551cc73d33f31f5b8833bf9366ad1092df40a46c568b9ce1f06882523933fb80

| condition | policy | tau | m | h | recall_pct | net_m | kept_perfect | lost_perfect |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rule | greedy |  | 5 | 27 | 10.417 | 0 | 0 | 0 |
| rule | rgr_v1 |  | 15 | 17 | 33.333 | 10 | 0 | 0 |
| rule | rgr_v1_rematch |  | 16 | 16 | 37.500 | 11 | 0 | 0 |
| rule | rgr_unlocked_rule |  | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A0_ref | A0_ref__delta_recall_ridge__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A0_ref | A0_ref__delta_recall_ridge__tau-0.005 | -0.005 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A1_paper_eq | A1_paper_eq__delta_recall_ridge__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A1_paper_eq | A1_paper_eq__delta_recall_ridge__tau-0.005 | -0.005 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A2_cls_keep0 | A2_cls_keep0__gain_loss_cls_logistic__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A2_cls_keep0 | A2_cls_keep0__gain_loss_cls_logistic__tau-0.005 | -0.005 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A3_hard_oof | A3_hard_oof__delta_recall_ridge__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A3_hard_oof | A3_hard_oof__delta_recall_ridge__tau-0.005 | -0.005 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A0_obj_delta_m | A0_obj_delta_m__delta_m_ridge__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A0_obj_delta_m | A0_obj_delta_m__delta_m_ridge__tau-0.005 | -0.005 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A4_qwen3_k | A4_qwen3_k__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A5_models_k32 | A5_models_k32__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A6_all9 | A6_all9__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |
| A6_all9_lomo_no_qwen2.5-72b | A6_all9_lomo_no_qwen2.5-72b__tau0.0 | 0.0 | 18 | 14 | 43.750 | 13 | 0 | 0 |

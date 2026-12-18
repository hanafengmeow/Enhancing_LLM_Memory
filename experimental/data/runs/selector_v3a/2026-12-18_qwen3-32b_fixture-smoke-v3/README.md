# 2026-12-18_qwen3-32b_fixture-smoke-v3

CPU fixture smoke run for Selector V3-A (A0-A6, unconfounded A2/A3, true per-model LOMO).

- schema_version: selector_v3_1
- feature_schema_hash: 551cc73d33f31f5b8833bf9366ad1092df40a46c568b9ce1f06882523933fb80

| condition | eval_model | train_models | policy | tau | m | h | recall_pct | net_m | kept_p | lost_p |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rule | qwen3-32b | none | greedy__qwen3-32b |  | 5 | 27 | 10.417 | 0 | 0 | 0 |
| rule | qwen3-32b | none | rgr_v1__qwen3-32b |  | 15 | 17 | 35.417 | 10 | 0 | 0 |
| rule | qwen3-32b | none | rgr_v1_rematch__qwen3-32b |  | 15 | 17 | 35.417 | 10 | 0 | 0 |
| rule | qwen3-32b | none | rgr_unlocked_rule__qwen3-32b |  | 17 | 15 | 41.667 | 12 | 0 | 0 |
| rule | qwen2.5-72b | none | greedy__qwen2.5-72b |  | 5 | 27 | 10.417 | 0 | 0 | 0 |
| rule | qwen2.5-72b | none | rgr_v1__qwen2.5-72b |  | 12 | 20 | 29.167 | 7 | 0 | 0 |
| rule | qwen2.5-72b | none | rgr_v1_rematch__qwen2.5-72b |  | 14 | 18 | 33.333 | 9 | 0 | 0 |
| rule | qwen2.5-72b | none | rgr_unlocked_rule__qwen2.5-72b |  | 16 | 16 | 37.500 | 11 | 0 | 0 |
| rule | llama-3.3-70b | none | greedy__llama-3.3-70b |  | 5 | 27 | 10.417 | 0 | 0 | 0 |
| rule | llama-3.3-70b | none | rgr_v1__llama-3.3-70b |  | 11 | 21 | 22.917 | 6 | 0 | 0 |
| rule | llama-3.3-70b | none | rgr_v1_rematch__llama-3.3-70b |  | 13 | 19 | 29.167 | 8 | 0 | 0 |
| rule | llama-3.3-70b | none | rgr_unlocked_rule__llama-3.3-70b |  | 16 | 16 | 35.417 | 11 | 0 | 0 |
| A0_ref | qwen3-32b | qwen3-32b | A0_ref__delta_recall_ridge__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A0_ref | qwen3-32b | qwen3-32b | A0_ref__delta_recall_ridge__tau-0.005 | -0.005 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A0_obj_delta_m | qwen3-32b | qwen3-32b | A0_obj_delta_m__delta_m_ridge__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A0_obj_delta_m | qwen3-32b | qwen3-32b | A0_obj_delta_m__delta_m_ridge__tau-0.005 | -0.005 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A0_cls_unweighted | qwen3-32b | qwen3-32b | A0_cls_unweighted__gain_loss_cls_logistic__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A0_cls_unweighted | qwen3-32b | qwen3-32b | A0_cls_unweighted__gain_loss_cls_logistic__tau-0.005 | -0.005 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A1_paper_eq | qwen3-32b | qwen3-32b | A1_paper_eq__delta_recall_ridge__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A1_paper_eq | qwen3-32b | qwen3-32b | A1_paper_eq__delta_recall_ridge__tau-0.005 | -0.005 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A2_ridge_cls_w | qwen3-32b | qwen3-32b | A2_ridge_cls_w__delta_recall_ridge__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A2_ridge_cls_w | qwen3-32b | qwen3-32b | A2_ridge_cls_w__delta_recall_ridge__tau-0.005 | -0.005 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A2_cls_weighted | qwen3-32b | qwen3-32b | A2_cls_weighted__gain_loss_cls_logistic__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A2_cls_weighted | qwen3-32b | qwen3-32b | A2_cls_weighted__gain_loss_cls_logistic__tau-0.005 | -0.005 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A3_hard_over_A1 | qwen3-32b | qwen3-32b | A3_hard_over_A1__delta_recall_ridge__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A3_hard_over_A1 | qwen3-32b | qwen3-32b | A3_hard_over_A1__delta_recall_ridge__tau-0.005 | -0.005 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A4_qwen3_k | qwen3-32b | qwen3-32b | A4_qwen3_k__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A5_lomo_qwen3-32b | qwen3-32b | llama-3.3-70b,qwen2.5-72b | A5_lomo_qwen3-32b__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A5_lomo_qwen2.5-72b | qwen2.5-72b | llama-3.3-70b,qwen3-32b | A5_lomo_qwen2.5-72b__tau0.0 | 0.0 | 16 | 16 | 37.500 | 11 | 0 | 0 |
| A5_lomo_llama-3.3-70b | llama-3.3-70b | qwen2.5-72b,qwen3-32b | A5_lomo_llama-3.3-70b__tau0.0 | 0.0 | 16 | 16 | 35.417 | 11 | 0 | 0 |
| A6_lomo_qwen3-32b | qwen3-32b | llama-3.3-70b,qwen2.5-72b | A6_lomo_qwen3-32b__tau0.0 | 0.0 | 17 | 15 | 41.667 | 12 | 0 | 0 |
| A6_lomo_qwen2.5-72b | qwen2.5-72b | llama-3.3-70b,qwen3-32b | A6_lomo_qwen2.5-72b__tau0.0 | 0.0 | 16 | 16 | 37.500 | 11 | 0 | 0 |
| A6_lomo_llama-3.3-70b | llama-3.3-70b | qwen2.5-72b,qwen3-32b | A6_lomo_llama-3.3-70b__tau0.0 | 0.0 | 16 | 16 | 35.417 | 11 | 0 | 0 |

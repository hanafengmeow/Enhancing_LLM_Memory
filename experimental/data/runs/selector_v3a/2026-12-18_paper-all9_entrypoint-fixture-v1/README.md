# 2026-12-18_paper-all9_entrypoint-fixture-v1

Unified Paper CPU study (9-view joint, full-K model LOMO, A0-A3 controls, serialized frozen judges).

- schema_version: selector_v3_1
- feature_schema_hash: 551cc73d33f31f5b8833bf9366ad1092df40a46c568b9ce1f06882523933fb80

| condition | eval | train_models | train_ks | tau | m | h | recall_pct | net_m | n_edits |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| rule | qwen3-32b_k8 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | qwen3-32b_k8 | none | none |  | 8 | 16 | 25.000 | 4 | 13 |
| rule | qwen3-32b_k8 | none | none |  | 8 | 16 | 25.000 | 4 | 13 |
| rule | qwen3-32b_k8 | none | none |  | 13 | 11 | 41.667 | 9 | 16 |
| rule | qwen3-32b_k16 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | qwen3-32b_k16 | none | none |  | 9 | 15 | 27.778 | 5 | 9 |
| rule | qwen3-32b_k16 | none | none |  | 9 | 15 | 27.778 | 5 | 9 |
| rule | qwen3-32b_k16 | none | none |  | 12 | 12 | 38.889 | 8 | 13 |
| rule | qwen3-32b_k32 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | qwen3-32b_k32 | none | none |  | 11 | 13 | 33.333 | 7 | 11 |
| rule | qwen3-32b_k32 | none | none |  | 12 | 12 | 36.111 | 8 | 14 |
| rule | qwen3-32b_k32 | none | none |  | 12 | 12 | 36.111 | 8 | 14 |
| rule | qwen2.5-72b_k8 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | qwen2.5-72b_k8 | none | none |  | 7 | 17 | 19.444 | 3 | 10 |
| rule | qwen2.5-72b_k8 | none | none |  | 8 | 16 | 25.000 | 4 | 13 |
| rule | qwen2.5-72b_k8 | none | none |  | 11 | 13 | 36.111 | 7 | 13 |
| rule | qwen2.5-72b_k16 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | qwen2.5-72b_k16 | none | none |  | 9 | 15 | 30.556 | 5 | 10 |
| rule | qwen2.5-72b_k16 | none | none |  | 9 | 15 | 30.556 | 5 | 13 |
| rule | qwen2.5-72b_k16 | none | none |  | 13 | 11 | 41.667 | 9 | 15 |
| rule | qwen2.5-72b_k32 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | qwen2.5-72b_k32 | none | none |  | 11 | 13 | 36.111 | 7 | 10 |
| rule | qwen2.5-72b_k32 | none | none |  | 12 | 12 | 38.889 | 8 | 12 |
| rule | qwen2.5-72b_k32 | none | none |  | 13 | 11 | 41.667 | 9 | 14 |
| rule | llama-3.3-70b_k8 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | llama-3.3-70b_k8 | none | none |  | 9 | 15 | 30.556 | 5 | 11 |
| rule | llama-3.3-70b_k8 | none | none |  | 11 | 13 | 36.111 | 7 | 15 |
| rule | llama-3.3-70b_k8 | none | none |  | 13 | 11 | 41.667 | 9 | 16 |
| rule | llama-3.3-70b_k16 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | llama-3.3-70b_k16 | none | none |  | 10 | 14 | 33.333 | 6 | 9 |
| rule | llama-3.3-70b_k16 | none | none |  | 10 | 14 | 33.333 | 6 | 9 |
| rule | llama-3.3-70b_k16 | none | none |  | 11 | 13 | 36.111 | 7 | 13 |
| rule | llama-3.3-70b_k32 | none | none |  | 4 | 20 | 11.111 | 0 | 0 |
| rule | llama-3.3-70b_k32 | none | none |  | 7 | 17 | 22.222 | 3 | 9 |
| rule | llama-3.3-70b_k32 | none | none |  | 9 | 15 | 27.778 | 5 | 12 |
| rule | llama-3.3-70b_k32 | none | none |  | 12 | 12 | 36.111 | 8 | 16 |
| A0_ref | qwen3-32b_k32 | qwen3-32b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 16 |
| A0_obj_delta_m | qwen3-32b_k32 | qwen3-32b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 14 |
| A0_cls_unweighted | qwen3-32b_k32 | qwen3-32b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 11 |
| A1_paper_eq | qwen3-32b_k32 | qwen3-32b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 16 |
| A2_ridge_cls_w | qwen3-32b_k32 | qwen3-32b | 32 | 0.0000 | 12 | 12 | 36.111 | 8 | 16 |
| A2_cls_weighted | qwen3-32b_k32 | qwen3-32b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 11 |
| A3_hard_over_A1 | qwen3-32b_k32 | qwen3-32b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 17 |
| A4_qwen3_k | qwen3-32b_k8 | qwen3-32b | 8,16,32 | 0.0000 | 13 | 11 | 41.667 | 9 | 15 |
| A4_qwen3_k | qwen3-32b_k16 | qwen3-32b | 8,16,32 | 0.0000 | 12 | 12 | 38.889 | 8 | 11 |
| A4_qwen3_k | qwen3-32b_k32 | qwen3-32b | 8,16,32 | 0.0000 | 12 | 12 | 36.111 | 8 | 11 |
| A6_joint_all9 | qwen3-32b_k8 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 13 | 11 | 41.667 | 9 | 15 |
| equal_budget_rule | qwen3-32b_k8 | none | none |  | 13 | 11 | 41.667 | 9 | 15 |
| A6_joint_all9 | qwen3-32b_k16 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 12 | 12 | 38.889 | 8 | 9 |
| equal_budget_rule | qwen3-32b_k16 | none | none |  | 12 | 12 | 38.889 | 8 | 9 |
| A6_joint_all9 | qwen3-32b_k32 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 12 | 12 | 36.111 | 8 | 12 |
| equal_budget_rule | qwen3-32b_k32 | none | none |  | 12 | 12 | 36.111 | 8 | 12 |
| A6_joint_all9 | qwen2.5-72b_k8 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 11 | 13 | 36.111 | 7 | 12 |
| equal_budget_rule | qwen2.5-72b_k8 | none | none |  | 11 | 13 | 36.111 | 7 | 12 |
| A6_joint_all9 | qwen2.5-72b_k16 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 12 | 12 | 38.889 | 8 | 14 |
| equal_budget_rule | qwen2.5-72b_k16 | none | none |  | 13 | 11 | 41.667 | 9 | 14 |
| A6_joint_all9 | qwen2.5-72b_k32 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 14 | 10 | 47.222 | 10 | 12 |
| equal_budget_rule | qwen2.5-72b_k32 | none | none |  | 14 | 10 | 47.222 | 10 | 12 |
| A6_joint_all9 | llama-3.3-70b_k8 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 15 | 9 | 50.000 | 11 | 18 |
| equal_budget_rule | llama-3.3-70b_k8 | none | none |  | 13 | 11 | 41.667 | 9 | 16 |
| A6_joint_all9 | llama-3.3-70b_k16 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 11 | 13 | 36.111 | 7 | 12 |
| equal_budget_rule | llama-3.3-70b_k16 | none | none |  | 11 | 13 | 36.111 | 7 | 12 |
| A6_joint_all9 | llama-3.3-70b_k32 | llama-3.3-70b,qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 12 | 12 | 36.111 | 8 | 12 |
| equal_budget_rule | llama-3.3-70b_k32 | none | none |  | 13 | 11 | 41.667 | 9 | 12 |
| A5_lomo_qwen3-32b | qwen3-32b_k8 | llama-3.3-70b,qwen2.5-72b | 32 | 0.0050 | 13 | 11 | 41.667 | 9 | 16 |
| A5_lomo_qwen3-32b | qwen3-32b_k16 | llama-3.3-70b,qwen2.5-72b | 32 | 0.0050 | 12 | 12 | 38.889 | 8 | 13 |
| A5_lomo_qwen3-32b | qwen3-32b_k32 | llama-3.3-70b,qwen2.5-72b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 14 |
| A5_lomo_qwen2.5-72b | qwen2.5-72b_k8 | llama-3.3-70b,qwen3-32b | 32 | 0.0050 | 11 | 13 | 36.111 | 7 | 16 |
| A5_lomo_qwen2.5-72b | qwen2.5-72b_k16 | llama-3.3-70b,qwen3-32b | 32 | 0.0050 | 12 | 12 | 38.889 | 8 | 18 |
| A5_lomo_qwen2.5-72b | qwen2.5-72b_k32 | llama-3.3-70b,qwen3-32b | 32 | 0.0050 | 14 | 10 | 47.222 | 10 | 12 |
| A5_lomo_llama-3.3-70b | llama-3.3-70b_k8 | qwen2.5-72b,qwen3-32b | 32 | 0.0050 | 15 | 9 | 50.000 | 11 | 15 |
| A5_lomo_llama-3.3-70b | llama-3.3-70b_k16 | qwen2.5-72b,qwen3-32b | 32 | 0.0050 | 11 | 13 | 36.111 | 7 | 11 |
| A5_lomo_llama-3.3-70b | llama-3.3-70b_k32 | qwen2.5-72b,qwen3-32b | 32 | 0.0050 | 12 | 12 | 36.111 | 8 | 11 |
| A6_lomo_qwen3-32b | qwen3-32b_k8 | llama-3.3-70b,qwen2.5-72b | 8,16,32 | 0.0050 | 13 | 11 | 41.667 | 9 | 13 |
| A6_lomo_qwen3-32b | qwen3-32b_k16 | llama-3.3-70b,qwen2.5-72b | 8,16,32 | 0.0050 | 12 | 12 | 38.889 | 8 | 9 |
| A6_lomo_qwen3-32b | qwen3-32b_k32 | llama-3.3-70b,qwen2.5-72b | 8,16,32 | 0.0050 | 12 | 12 | 36.111 | 8 | 12 |
| A6_lomo_qwen2.5-72b | qwen2.5-72b_k8 | llama-3.3-70b,qwen3-32b | 8,16,32 | 0.0050 | 12 | 12 | 38.889 | 8 | 11 |
| A6_lomo_qwen2.5-72b | qwen2.5-72b_k16 | llama-3.3-70b,qwen3-32b | 8,16,32 | 0.0050 | 13 | 11 | 44.444 | 9 | 14 |
| A6_lomo_qwen2.5-72b | qwen2.5-72b_k32 | llama-3.3-70b,qwen3-32b | 8,16,32 | 0.0050 | 14 | 10 | 47.222 | 10 | 14 |
| A6_lomo_llama-3.3-70b | llama-3.3-70b_k8 | qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 15 | 9 | 50.000 | 11 | 18 |
| A6_lomo_llama-3.3-70b | llama-3.3-70b_k16 | qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 11 | 13 | 36.111 | 7 | 11 |
| A6_lomo_llama-3.3-70b | llama-3.3-70b_k32 | qwen2.5-72b,qwen3-32b | 8,16,32 | 0.0050 | 12 | 12 | 36.111 | 8 | 12 |

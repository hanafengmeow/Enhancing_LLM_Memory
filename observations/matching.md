# Matching: scoring and name matching

Match levels L1-L4, chance matches, metric behaviour. Format and rules: [README.md](README.md).

Match levels (the prior work's matcher): L1 exactly the same; L2 the same without accents; L3 also without dots;
L4 the same surname and first initial. Surname alone (L5) does not count.

### 2026-11-01 l4-chance-example
- What was seen: the sampled name "Maria Aparecida dos Santos" counts as a match for the true author M. E. Santos at L4.
- Data: gen_select/data/runs/sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4; T=0.7.
- Reproduce: gen-select's scratch script name_example.py (outside the repo).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: how often L4 matches occur by chance (against another paper's authors).
- Tags: L4, sampling
- See also: matching.md 2026-10-26 caa-test-rescues-l4

### 2026-10-26 caa-test-rescues-l4
- What was seen: of the 49 known test papers that go from M = 0 to M > 0 under the chosen setting, 10 match at L1, 1 at L2 and 38 at L4; 36 papers go from M > 0 to M = 0.
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/rescues.csv; setting real-c1-mean-L24-a0.1544-p1gen-plus; split v3 test, 2,274 known papers; open question.
- Reproduce: the known rows of rescues.csv, by match level.
- Checked: read by new-method in rescues.csv (2026-11-01).
- Not measured: the chance rate of L4 matches on these papers.
- Tags: L24, test, known, L4
- See also: interventions.md 2026-11-01 caa-test-rescues-random

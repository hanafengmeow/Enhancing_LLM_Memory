# Matching: scoring and name matching

Match levels L1-L4, chance matches, metric behaviour. Format and rules: [README.md](README.md).

Match levels (the prior work's matcher): L1 exactly the same; L2 the same without accents; L3 also without dots;
L4 the same surname and first initial. Surname alone (L5) does not count.

### 2026-11-01 step1-comma-split-names
- What was seen: 124 of the Step 1 open answers parsed as clean_list have a comma inside a ";"-separated segment. In 65 of them the parser returned more names than segments: "Ivanov, A. P.; Petrov, S. V." gives 4 names, "Ivanov", "A. P.", "Petrov", "S. V.". Of the 65, 6 have m > 0 and none has HR2 <= 0.5. Zhiqi's appendix J counts 129 such answers.
- Data: data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100/open_results.jsonl (columns parse_class, generated_text, names, m, hr2); Qwen3-32B; all 9,108 papers; open question. Zhiqi's count: his repo at 8930ef2, experiment_files/351_stage10/reports/methods/parts/J_dua_package.html.
- Reproduce: for clean_list rows, split generated_text on ";" and count the rows with a comma in a segment, and among them those with len(names) > the number of segments.
- Checked: recomputed by zhiqi-progress (2026-11-01); the 129 is their claim (Zhiqi).
- Not measured: how the h (made-up names) of these 65 answers change under a parser that keeps "surname, initials" together.
- Tags: parsing, Step 1, open question
- See also: matching.md 2026-11-01 jlens-dua-matcher-l4

### 2026-11-01 jlens-dua-matcher-l4
- What was seen: re-scoring our Step 1 open answers with the prior work's NameMatcher at threshold L4 gives the same (m, h, u) as our labels for 9,095 of 9,108 papers.
- Data: Zhiqi's repo at 8930ef2, experiment_files/351_stage10/reports/methods/parts/J_dua_package.html (appendix J); our filter/2026-10-15_qwen3-32b_v3-measure-a100 answers as shipped to him (~/Desktop/zhiqi_qwen3-32b_labels_2026-10-15/).
- Reproduce: their appendix J.
- Checked: their claim (Zhiqi); not recomputed.
- Not measured: which 13 papers differ and why.
- Tags: matching, L4, Step 1
- See also: matching.md 2026-11-01 step1-comma-split-names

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

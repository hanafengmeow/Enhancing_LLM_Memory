# Generation: the model's own open answers

Greedy and sampled answers, number of names, invented names, temperature, coverage across samples, tool use. Format
and rules: [README.md](README.md).

### 2026-11-01 neighbour-search-tool-use
- What was seen: given an optional external search tool, the model always uses it on our authorship questions; on other knowledge, such as physics, it sometimes does not.
- Data: a neighbouring group's result, relayed by the bipo session on 2026-11-01; model and question set not stated.
- Reproduce: unknown.
- Checked: their claim (neighbouring group); source document not named.
- Not measured: anything on our runs.
- Tags: tool use
- See also: recognition.md 2026-11-01 neighbour-self-confidence

### 2026-11-01 coverage-greedy-miss
- What was seen: the share of papers whose greedy answer names no true author but at least one of the first k sampled answers does: 23.6% (T=0.7, k=30), 29.8% (T=0.7, k=70), 26.5% (T=1.0, k=30), 32.2% (T=1.0, k=50).
- Data: gen_select/data/runs/sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4 (T=0.7, top-p 0.8, top-k 20) and gen_select/data/runs/sample/2026-10-28_qwen3-32b_t10-nocut (Minyan's answers, T=1.0, no cut); all 9,108 papers; matcher L1-L4.
- Reproduce: gen-select's scratch script quick_k2.py (outside the repo; the Google Doc Result tab, Table 1).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: the chance rate (the same best-of-k against another paper's authors); known papers alone.
- Tags: sampling, temperature, coverage
- See also: generation.md 2026-10-26 minyan-sample-coverage; selection.md 2026-11-01 top-list-per-100

### 2026-10-26 minyan-sample-coverage
- What was seen: 50, 100 and 200 samples reach 24%, 30% and 36% of true authors; the topic baseline 2%, 3%, 4%. On known papers, 42% (2,625 of 6,179) have a true author that some of 50 samples names and the default answer misses.
- Data: Minyan's slide 15 in the deck "Capstone-Research result"; 1,023-paper subset for the sample sweep; her labels.
- Reproduce: her runs, not in our repo.
- Checked: their claim (Minyan).
- Not measured: on split v3 with our labels.
- Tags: sampling, coverage
- See also: generation.md 2026-11-01 coverage-greedy-miss

### 2026-10-15 step1-matches-prior
- What was seen: Step 1 names 1,193 true authors over 9,108 papers against 1,202 in the old team's Qwen3-32B run; mean HR2 0.970 against 0.969.
- Data: data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100; Qwen3-32B bf16, A100; open question, greedy, 96 tokens.
- Reproduce: sum of M and mean of HR2 over the run's open answers.
- Checked: read in HANDOFF.md, not recomputed.
- Not measured: -
- Tags: Step 1, baseline
- See also: -

# Recognition: the multiple choice, labels and groups

Position preference, floors with a swapped or hidden title, labels and groups, self-assessed confidence. Format and
rules: [README.md](README.md).

### 2026-11-16 zhiqi-groups-are-ours
- What was seen: across all 9,108 papers, Zhiqi's plain group column equals ours paper for paper: target = known 5,680, control = unknown 2,220, excluded = notsure 994, guard = recalled 214. His group_tight (Stages 10-13) keeps as target the 4,621 known papers with all 4 orders right and mean true-option probability >= 0.5, and as control all 2,220 unknown papers. His 391_groups split R0 papers (m = 0) by that rule: A 4,110 (all known), B 2,186 (all unknown), U0 2,002 (1,030 known + 972 notsure). His Stage 11/12 patching sample is 593 known + 593 unknown papers (seed 11): 519 in our test part, 353 tune, 314 build.
- Data: Zhiqi's repo at f933662, experiment_files/351_stage10/cohort/papers.parquet (columns group, group_tight, recall_level, mc_team_outcome_tight), 361_stage11/config/sample.parquet; our data/splits/v3/split.csv.
- Reproduce: join on paper_id; crosstab.
- Checked: recomputed by zhiqi-progress (2026-11-16); the plain-group crosstab twice, independently.
- Not measured: -
- Tags: groups, labels, split v3, overlap
- See also: recognition.md 2026-10-31 jlens-mc-first-of-4

### 2026-11-01 jlens-name-prior
- What was seen: the model's output score for the true authors' names (log10(1/rank)), target minus control within citation bin, under three prompts:

  | Prompt | Target minus control |
  |---|---|
  | No paper at all ("The following is the name of a researcher.\nName:") | +0.047 [+0.031, +0.062] |
  | The author prompt with the title deleted | +0.087 [+0.070, +0.103] |
  | The true title | +0.247 [+0.229, +0.266] |

  Their CPU decomposition of the target-minus-control gap: prior +0.087, topic -0.047, paper-specific +0.207.
- Data: Zhiqi's repo at 181fd86, experiment_files/371_stage12/reports/stage12_report.md table N2 and 371_stage12/reports/stage12_cpu_report.md part A (decomposition); Qwen3-32B; target = group_tight, control = 1 or 0 of 4 orders right.
- Reproduce: their Stage 12 N2 and CPU part A.
- Checked: their claim (Zhiqi); read in both reports by zhiqi-progress (2026-11-01); decomposition row all_tokens: +0.087 [+0.070, +0.103], -0.047 [-0.055, -0.038], +0.207 [+0.195, +0.220].
- Not measured: with our chat template; the same split on our known and unknown groups of split v3.
- Tags: name prior, target, control
- See also: recognition.md 2026-10-31 jlens-mc-first-of-4

### 2026-11-01 neighbour-self-confidence
- What was seen: when the model rates its own answers to the open authorship question, its stated confidence is lower than how well those answers do.
- Data: a neighbouring group's result, relayed by the bipo session on 2026-11-01; model, papers and method not stated.
- Reproduce: unknown.
- Checked: their claim (neighbouring group); source document not named.
- Not measured: anything on our runs.
- Tags: self-assessment, open question
- See also: generation.md 2026-11-01 neighbour-search-tool-use

### 2026-10-31 jlens-mc-first-of-4
- What was seen: scored by the mean log10(1/rank) of a list's tokens, the true list scores highest of the 4 multiple-choice options for:
  - with the true title: 77.1% of target and 40.6% of control papers (all: 62.5%);
  - with the title deleted: 26.9% and 24.8% (all: 25.5%).
  Target-minus-control margin within bin: +0.236 with the true title, +0.032 with the title deleted.
- Data: Zhiqi's repo github.com/ZhiQ1/jlens-authorship-recall at 181fd86, experiment_files/371_stage12/reports/stage12_report.md table N1. Qwen3-32B. Papers: "R0/R1", i.e. every paper but the 214 recalled ones (8,894 of 9,108). Target = group_tight (4,621); control = 1 or 0 of 4 orders right (2,220). A plain completion prompt, not our chat template.
- Reproduce: their N1 table.
- Checked: their claim (Zhiqi), read by zhiqi-progress.
- Not measured: the same score on split v3's known papers with our prompt.
- Tags: multiple choice, target, control
- See also: generation.md 2026-10-15 step1-matches-prior

### 2026-10-26 minyan-swapped-title-floor
- What was seen: with another paper's title, 16% of papers still pick the true list in at least 3 of 4 orders; with the title hidden, 24%; with wrong teams from the same years, the hidden-title rate is 18%. With the model's own most frequent wrong lists as options, known falls from 70% to 41% (2,009 of 6,179 known papers become unknown).
- Data: Minyan's slide 14 in the deck "Capstone-Research result"; her labels (recalled 222, known 6,179, notsure 924, unknown 1,783); controls on 1,023 papers.
- Reproduce: her runs, not in our repo.
- Checked: their claim (Minyan).
- Not measured: the floor on split v3 with our labels.
- Tags: multiple choice, floor
- See also: recognition.md 2026-10-15 low-bin-pass-rate

### 2026-10-18 gap-true-list-best
- What was seen: among 20 candidate lists (the true one and 19 real teams of other papers), the true list has the best log p for 38.1% of papers (chance 5%), from 17.0% in bin 0-2 to 88.5% in bin 4097+.
- Data: data/runs/gap/2026-10-18_qwen3-32b_v3-candidates; Qwen3-32B; all 9,108 papers; open question followed by each candidate list.
- Reproduce: per paper, the rank of the true list's log p among its 20 candidates.
- Checked: read in HANDOFF.md and docs/experiment_design.md step 3.5, not recomputed.
- Not measured: the same with the model's own wrong answers as candidates.
- Tags: log p, citation bin
- See also: recognition.md 2026-10-31 jlens-mc-first-of-4

### 2026-10-15 label-groups
- What was seen: of 9,108 papers, recalled 214 (HR2 <= 0.5), known 5,680 (HR2 > 0.5, a >= 3), notsure 994 (a = 2), unknown 2,220 (a <= 1); a = orders of the 4-option multiple choice won.
- Data: data/runs/label/2026-10-15_qwen3-32b_v3_pilot, column group; Qwen3-32B.
- Reproduce: count the column group.
- Checked: read in HANDOFF.md and docs/experiment_design.md step 2, not recomputed.
- Not measured: -
- Tags: groups, labels
- See also: recognition.md 2026-10-15 low-bin-pass-rate

### 2026-10-15 low-bin-pass-rate
- What was seen: in citation bin 0-2, 38.6% of papers pass under group (a >= 3) and 25.5% under group_tight (a = 4 and p_true >= 0.5); a fixed preference for one team gives a = 4 for 25% of papers.
- Data: data/runs/label/2026-10-15_qwen3-32b_v3_pilot; Qwen3-32B; multiple choice.
- Reproduce: pass rates per citation_bin.
- Checked: read in docs/discussions/analysis/README.md F1, not recomputed.
- Not measured: -
- Tags: citation bin, floor
- See also: recognition.md 2026-10-26 minyan-swapped-title-floor

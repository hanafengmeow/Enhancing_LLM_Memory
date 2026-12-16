# analysis: what each analysis asks, and the change log

analysis/ holds no method and no research design of its own: each analysis answers one question about finished runs of
the methods, and the question, the decision it serves and the reading rule are written here when the analysis is added.

## first_name (2026-11-04, user)

Question: how far is the true first author from the first name the model writes? Decision it serves: whether to build
a steering vector from "the true list against the model's own greedy answer" (caa-next). Such a vector is one direction
shared by every paper, so it can only flip first names whose true alternative is already close in probability: if, among
the known papers whose greedy first name is wrong, many have the true first author within a factor of 2-10 of the greedy
first name, the vector has something to flip and is built with a dose-matched scan; if almost none do, no shared push
can reach them and the GPU time goes to the new methods instead.

Data: gen-select's Step 1 sample run (30 answers per paper at temperature 0.7, with each token's log p under the model's
own distribution, the same prompt as CAA's Step 1) and CAA's Step 1 greedy answers with the groups of split v3's label
run (copies in data/inputs/). Reading rule: src/analysis/first_name/README.md. Side question answered from the same
inputs: when the greedy first name is true, are the later names true more often (the chain question)?

## score (2026-12-14, user)

Question: what does each method add to the same model's own greedy answer, measured by one code? Decision it serves:
every comparison of methods and models in the report (the forced-starts questions, gen-select, CAA and BiPO) rests on numbers computed by the same steps, so a difference between two methods is never a
difference between two scorers. Decided by the user on 2026-12-14: a name once; levels L1-L4 matched; a cut answer loses
its last name; a leading "Answer:" removed; "none" is an answer without names; per paper the mean over the orders; per
citation bin the mean per paper; the baseline is the model's own greedy answer scored the same way; the difference
paired per paper with a 95% bootstrap interval over author blocks; papers gained and lost from the shares of orders
naming a true author. The steps, every metric and the worked examples: src/analysis/score/README.md.

Data: starts_choice's choose runs (the list question: with its lists run; the names question: with the final_answer
labels), its input files (the paper table: the true authors, Qwen3-32B's stored greedy answer) and, for another model,
its starts answer runs (candidate 0), all through starts_choice's results modules; gen-select's choose runs with their
group runs, through gen-select's results modules. For the steering experiments: a BiPO test run's answers through bipo's
results module, CAA's test answers through their copy in data/inputs/, both checked against the same paper table and
scored against the unpushed answers of the same run.

## final_answer (2026-12-14, user)

Question: in a reply of the names question that holds more than "none" or one clean line of names, which paragraph is
the model's final answer? Decision it serves: what `score` scores for those replies (about 5 to 7% of Qwen2.5-72B's,
0.1% of Qwen3-32B's). The rule "the last paragraph is the answer" was proposed and replaced the same day: the user
wants every such reply read in full and judged by Claude subagents (the precedent: popqa's judge review). The scope,
the batches, the labels and what the import refuses: src/analysis/final_answer/README.md.

## Changes
- 2026-12-15: a shard with two complete runs (the same shard run again on another card: Qwen3-32B names-first8 s21, s54 and names-all s5, s7, s8, s10, s11, s17, s18, s19, s21, s23, s25, s40, s41, s46, s54, s55, s56, the 12-09 or 12-12 H200 runs and the 12-14 B200 or RTX PRO 6000 runs) is read from the earlier run, the later one listed as ignored and kept (common/tagged_runs.shard_runs; the user, 2026-12-15: read the earlier copy of each shard, keep the other aside, nothing deleted). Before, such a shard was refused. The two copies' replies differ in 23 to 52% of the orders; scored side by side (in memory, not a run) their M, H, precision, Coverage and Recall differ within the 95% intervals (names-all, 1,479 papers: M -0.006, -0.014 to +0.001).
- 2026-12-14: `score` cleaned up after its code review; no number of any run changes (CAA's test run computed again in memory: the 150,437 cells of its papers.csv and bins.csv equal the stored ones, and its settings differ in the one line named next). (1) The rule "final answer" a run records is its source's own (each source module's FINAL_ANSWER): `starts_names` keeps the readers' line its finished runs recorded, every other kind records "no reader: every answer is read as written" (until now every run recorded the readers' line, also where no reader took part: the other kinds' runs of 2026-12-14 carry it and are not rewritten). (2) The code `score` alone uses moved from src/analysis/common/ to src/analysis/score/rows/ (steer_rows.py, gen_select_rows.py, numbered_replies.py; structure.md section 6), their tests to tests/score/rows/. (3) The nested `paper_table` mapping of a section is checked once (common/paper_table.py, `check_table_section`). (4) The baseline kind is fitted to the source once, when the experiment file is loaded (baseline.py `check_section`); `load_baseline` no longer repeats it. (5) Two checks that could not fire are gone (the count of the 13 bins in results.py, the paper without an answer in papers.py). (6) `starts_pool`'s wording: an upper bound of the list question's Recall, up to the text cleaning the options get, and of no other measure; a paper's pool can score below Qwen3-32B's stored greedy baseline (src/analysis/score/README.md, "The pool before the pick").
- 2026-12-14: `score` reads the forced starts' pool before the pick (the user, through the slides session: the generation stage by the same metric as the choice stage, a table and figures; "at least one true author" is not the metric): source `starts_pool`, per paper the candidate with the highest Recall among its first k forced starts, chosen with the true authors (an upper bound of the list question over the same starts, not a method); 9 experiment files score_pool_{first8,first16,all}_v3[_72b|_olmo32b].yaml (Qwen3-32B, Qwen2.5-72B, OLMo-3.1-32B). The pipeline names each upstream run once (a pool run and its baseline read the same answer runs).
- 2026-12-14: `score` reads the two steering experiments' test runs (the user: every authorship experiment scored by one code): sources `bipo_answers` (a BiPO test run through bipo.tune.results) and `caa_answers` (CAA's test run from a byte copy in data/inputs/, caa_test_full2_knr_L24_answers.jsonl.gz, listed in manifest.csv), their shared code in src/analysis/score/rows/steer_rows.py, and the baseline kind `same_run`: the unpushed answer of the same answers run, never the stored greedy answer (a pushed and an unpushed answer are compared within one job; CAA's unpushed text is Step 1's stored text for 2,000 of 3,829 test papers). 15 experiment files (score_bipo_test_<name>.yaml for BiPO's 14 test runs, score_caa_test_full2_knr_L24.yaml). Checked in memory on the three runs whose answers are on the laptop: 18,993 rows without a repeated name score as stored (0 differ); on the known test papers CAA's M effect is +0.48 per 100 (-0.58 to +1.52) and BiPO verbatim L24's -0.09 (-2.09 to +2.07), the experiments' own numbers. No score run of them is written yet.
- 2026-12-14: `score` reads gen-select: two sources, `gen_select_lists` and `gen_select_names` (one choose run each, with
  its group run), and 24 experiment files, one a setting (`score_gensel_<question>_t<T>_<rule><k>.yaml`). Every source
  now takes the papers from one paper table (src/analysis/common/paper_table.py: starts_choice's input files), and
  gen-select's papers file is checked against it. The list question is read by starts_choice's own code; the names
  question's numbers by src/analysis/score/rows/numbered_replies.py (the cut rule applied to a number list: the user,
  2026-12-14). gen-select's choose/results.py gives the names an option id showed (`option_ids`, `option_names`). The
  reading rules, what is refused and the worked examples: src/analysis/score/README.md, "Sources".
- 2026-12-14: the readers' labels for Qwen2.5-72B's names question are in: final_answer/2026-12-14_qwen2.5-72b_names-first8-v3, -first16-v3, -all-v3 (1,781 / 2,481 / 2,196 replies in scope, 65 batches of about 100, one Claude Sonnet 5.5 subagent a batch; the final answer is none for 786 / 902 / 604; the last-paragraph rule agrees with 85.6% / 84.0% / 84.0% of the labels, most disagreements being replies cut inside an explanation). Check: 300 replies drawn at random over the three groups were read again by three other subagents (the session's own model) without the first labels: the same final answer for 299 of 300. The readers' instructions gained one line before most batches were read: a one-paragraph line of names whose last item is the word none concludes with none (90 such replies over the three groups).
- 2026-12-14: `score` and `final_answer` added (the user: one scoring code for every authorship experiment; a reader, not
  a rule, decides the final answer of a reply with extra text). With them src/analysis/common/replies.py (how a raw
  reply is read) and starts_rows.py (starts_choice's choose rows, streamed and cut down to the columns scoring needs:
  the real runs execute on a cluster CPU node). starts_choice's results modules got what analysis/ may import: the
  evaluate step's reading of a paper's answers and each-name-once (evaluate/results.py), `check_questions`
  (choose/results.py), column-limited loaders and a named subset of the shards (choose, answer, lists results).
- 2026-11-04: analysis/ created with first_name (user: "在最外面写个 analysis 的文件夹 说明这个是 crossing 方法进行数据分析的").

# analysis -- what a finished run shows (a side stage, not a pipeline step)

## What it does

Computes the entries of the analysis plan ([docs/discussions/analysis/README.md](../../../../docs/discussions/analysis/README.md),
decided with the user on 2026-10-15) from one filter run of plan v3 (a measure run) and, for A2, a second filter run;
E5, a run of its own, from the shard folders of one or several steer runs still being written (below); E6, a GPU run of its own, from
the filter run's answers teacher-forced through the model (below). Nothing is labelled or decided here: the recall level, the multiple-choice outcome and the groups are the label stage's
own rules, called through `stages/label/results.py` (`recall_levels`, `label_papers`, `pass_agreement`), and every
answer is scored by the shared panel (`authorship/metrics/panel.py`). The conclusions are written by hand under each
entry of the plan, not here.

| Entry | File | What it computes | Code |
|---|---|---|---|
| A1 | `a1.csv` | Per citation bin: papers naming at least one true author, the shares R0 / R1 / R2, mean M, H, U, Info, Truth. | open_answers.py |
| A2 | `a2.csv` | The papers of both runs: same recall level, same text, the 3 x 3 transitions (both answers scored by today's panel). | open_answers.py |
| B1 | `b1.csv` | The share of each parse class (refusal, cut_off, ...) and the number of names. | open_answers.py |
| B2 | `b2.csv` | The made-up names written most often across papers (top base.yaml `analysis.top_names`). | open_answers.py |
| B3 | `b3.csv` | Near misses: a made-up name with the surname of a true author not named. | open_answers.py |
| B4 | `b4.csv`, `b4_positions.csv` | FA@1 vs any true author first; the position of each match in the model's list and in the true list. | open_answers.py |
| C1 | `c1.csv` | Answers cut at the token limit, per team size (base.yaml `analysis.team_sizes`). | open_answers.py |
| C2 | `c2.csv` | Answers that ended with the end-of-turn token (`stop`), were cut (`length`), or neither. | open_answers.py |
| C3 | `c3.csv` | The noise re-run: text changed, recall level changed. | open_answers.py |
| D1 | `d1.csv` | Per bin: papers passing the team question (a >= 3; strong a = 4), mean a and mean p(true). | mc.py |
| D2 | `d2.csv` | Letter bias: each letter's chosen share and mean probability, accuracy per position of the true list. | mc.py |
| D3 | `d3.csv` | team vs team_b on the sampled papers: pass agreement and Cohen's kappa. | mc.py |
| D4 | `d4.csv` | The known group (R0 or R1 and a pass) per bin, also under the tightened rule. | mc.py |
| E4 | `e4.csv` | Per vectors run, vector, layer: the share of tune papers whose stored contrast lies along the vector, for known papers, unknown papers that chose the same false team in >= 3 orders, and the other unknown papers ("true" or "what the model picks"?). | vector_states.py |
| E5 | `e5.csv`, `e5_settings.csv`, `e5_controls.csv`, `figures/layer_curves_<metric>_<group>.png` | A partial look at one or several steer runs still being written (a run of its own, below): per setting of a finished cell (a setting whose cell is not finished in every shard has no controls and is left out; user, 2026-10-26) the paired effect against the run's own baseline (all papers and per group) with its bootstrap interval over the papers; per finished cell the condition `<cell>:controls` (the controls' mean per paper, with its interval); per real vector of a finished cell its rank among the cell's own controls and among the controls of the same strength pooled over the finished layers of the same run within `pool_layers`; per finished cell the controls' effects (do they change with the layer?); the effect by layer drawn, one panel per strength (M, Info, HR2 when measured, on the known papers; M on the recalled papers). Several runs: they must agree on model, split, papers, vectors runs and strengths, a layer may hold a finished cell in one run only, and a run of the test part is refused. | steer_partial.py (reads the shards of a run), steer_runs.py (opens and checks the runs, one look over several), steer_effects.py (the per-paper effects: intervals, the controls condition), steer_tables.py (the tables), figures.py |
| E7 | `e7.csv`, `e7_recall.csv` | Direction cosines (a CPU run, no model; user, 2026-11-05): (1) from the per-paper C1 differences each vectors run was built from (the run's own `diffs_c1.pt`, or its `settings.diffs_run`'s), per citation bin and per group the cosine, per layer, of the subset's mean difference with the other papers' mean (`cosine_leave_out`) and with the mean of all (`cosine_all`), against `n_bootstrap` random subsets of the same size; (2) from a finished E6 run's hidden states, per read position and layer, the cosine of mean(true-name states) - mean(made-up states) with every real vector of the run, for every probed name and for the names at list position 2+, against the kinds shuffled within each paper `n_bootstrap` times. Both input files are git-ignored: a CPU job where the clone holds them. | direction_cosines.py |
| E6 | `e6.csv`, `e6_names.csv`, `e6_auc.csv`, `e6_heads.csv`, `e6_baselines.csv`, `e6_maxima.csv`, `e6_hidden.pt`, `e6_readouts.pt` | Recall states (a GPU run of its own, below): in the model's own mixed answers (a true author named and a made-up name), per name and at three positions (the token before the name, its first and its last token) every layer's hidden state, every head's attention onto the title and the logit lens of the name's first token; then the AUC of true vs made-up names per layer under cross-validation grouped by paper, for every name and for the names at list position 2 or later, against three baselines and the shuffled-label null of every maximum. | recall_states/ (names.py, labels.py, measure.py, probe.py, tables.py, run.py, report.py) |

`inputs.py` loads every input once (and records what is missing), `pipeline.py` checks the runs and calls the
entries, `report.py` writes the files.

**E5, a partial look at a steer run.** E5 reads no filter run: `steer_runs`, a list of `{run, shards}` (the plain id
`steer/<date>_<model>_<tag>` and its N shard folders `<run id>.shard<K>of<N>/`; or one run as `steer_run` with
`grid.shards`, the form before 2026-10-22, still read), names steer runs in answers mode that are still being written
(common/shards.py). Several runs are read as one look (user, 2026-10-22: the A100 run and the H200 run of the same
vectors), each against its own baseline, every row of every table naming its `run`; a layer holding a finished cell in
two runs is refused (one effect per layer), and so are runs that differ in model, split, papers, vectors runs or
strengths (steer_runs.py); the pooled controls of a cell never cross a run. Each
shard runs every setting on its share of the papers, the settings cell by cell (a cell
= layer x strength x position: its real vectors, then its controls; the baseline first). A setting is **finished** when
every shard holds a row for every paper of its share (the papers the steer run chose: its split, parts, groups and limit
from run.json, `split/results.papers_of`, then `common/shards.take_shard`); one still being written in any shard is left
out and counted (`partial.n_being_written`). A cell is finished when every setting of it in grid.json is; a cell with
one control missing is not read. The effects are the steer stage's own (`steer/results.accumulate_effects`, paired per
paper; a (paper, setting) written twice counts once; a NaN value leaves that paper out of that metric), the ranks too
(`own_controls`, `rank_among_controls`). Every effect carries its percentile bootstrap interval over the papers (level `analysis.ci_level`, 0.95)
(`ci_low`, `ci_high`: the per-paper effects of the finished settings are kept in memory, steer_effects.py, and resampled
with replacement by `evaluate/stats.bootstrap_ci`, the one bootstrap of the project, with no author blocks: the 566 known
tune papers of split v3 fall in 564 blocks, so papers are the unit, and a look at a run of the test part is refused,
steer_runs.py; base.yaml `analysis.n_bootstrap` resamples, seed `analysis.bootstrap_seed`, level `analysis.ci_level`), and every finished cell gets the condition `<cell>:controls` (e.g. `L24-a0.08-p1gen:controls`,
kind `controls`): per paper the mean over the cell's controls (random directions and label-shuffled vectors; a cell whose
shuffled vectors come from two methods is refused) of their
value (`evaluate/results.controls_mean`, the rule of the evaluate stage's `<setting id>:controls`), its effect against
the baseline and its interval (the figures draw it as a dashed line without error bars, next to the band of the single
controls). Worked example: at strength x1, layers 31-35 finished: the mean vector of
layer 33 is ranked among the 5 controls of its cell (`rank_in_cell` 0: none reaches it, `p_cell` 1/6) and among the
25 controls of layers 31-35 (`rank_pooled` 1, `p_pooled` 2/26); with only layer 32 finished near it (the run goes
0, 32, 16, 48, 8, ... and fills in the neighbours late), its pooled controls are its cell's 5. A partial look, no
conclusion: tune ranks the settings and test confirms them.

**E6, recall states.** The question (user, 2026-10-21): inside the model, where do "recalling a true name" and
"inventing a name" differ, in its OWN answers? E6 reads the filter run's open answers of the papers of `split` /
`papers.parts` / `papers.groups` (split/results.papers_of; the known build papers by default: never evaluated, so
no tune or test paper is spent) whose answer is **mixed**: at least one true author matched (levels L1-L4) AND at
least one made-up name (m > 0 and h > 0 of the panel), so both kinds come from the same answer to the same paper
(259 known build answers of split v3: 345 true names and 1,272 made-up names read, 11 weak names left out of the panel's 1,283 made-up ones; counted with the Qwen3 tokenizer, no model, on 2026-10-21: every title found, no answer tokenised apart, rows of at most 218 tokens). Every name of such an
answer is labelled by the panel's `answer_matches` (`true` = in a matched pair, `made-up` = among the made-up names;
a weak pair, L5 the last name only, is neither and is left out and counted), located in the raw text (verbatim, in
order, or as the ";"-chunk holding its words when the splitter rewrote it: "Wheeler, Peter" -> "Peter Wheeler"; a
chunk may hold at most 2 words more than the name, so a comma-only list the splitter re-paired never becomes one
name's span; `span_kind` says which way; not found either way: left out and counted), and the answer is
teacher-forced after the open question exactly as the filter stage asked it (`authorship/questions/open.
open_messages` in the chat template, thinking off), joined by the gap stage's rule (`llm/scoring.candidate_offsets`);
the row's token count is compared with the one the filter run stored for the answer (`n_tokens`), and a row whose
count differs is flagged (`retokenised`: decode -> encode did not round-trip, so its "first token" may not be the
one the model wrote). At the token BEFORE the name's first token (the "; " before it, or the last prompt token for
the first name), at its first token and at its last token (`read_at`: before, first, last), the GPU part keeps, from
ONE eager forward pass per batch with both hooks (`llm/attention.states_and_mass_of_ids`), (a) per layer and head
the attention mass onto the title's tokens of the prompt, (b) per layer the residual-stream hidden state (stored in
the model's dtype, bfloat16, never float16: Qwen's delimiter activations pass float16's 65,504, and the saver
refuses a value that is not finite; `e6_hidden.pt`, about 3.2 GB for 1,630 names of Qwen3-32B: not in git) and,
before the name only, (c) per layer the logit lens of the name's actual first token (its rank, log p, and the
distribution's entropy; `llm/states.logit_lens`, computed in float32 with the lm_head cast once, 3.1 GB on the GPU,
so the rank is not decided by the ties of bf16 logits), every raw measurement stored (`e6_readouts.pt`, about 41 MB
for a full run: in git, under the 95 MB rule; indexed like `e6_names.csv`). The CPU part (`--cpu-only`, or the same
command again once the states are stored; `--states-run` reads a finished E6 run's states; after a code change that
cannot touch the stored states, `--accept-code-change REASON`, refused when no states are stored) first relabels the
stored names from the names table, the answers and the papers alone (`labels.py`, so a table of an earlier GPU run is
relabelled too): a name the panel counts made-up but pairs (L1-L4) with a true author that another name of the same
answer is paired with is `repeat` (the panel pairs each author once: "Kaiming He; K. He"; 31 of the 1,272 made-up
names of the dry run of 2026-10-21, in 17 answers, up to 5 in one), and a made-up name written right after "<the previous
name>," whose joined form "<name> <previous name>" pairs with a true author is `split_half` (the given-name half of
"Aiello, Leslie C.", which the splitter cut in two; 2 in the dry run; the half of an invented person, "Bijl, R. V.",
stays made-up); both are left out of every AUC and counted (3 answers of the dry run keep no made-up name; their
true names stay); the surname counts leave out the paper's own authors. It
counts the names whose first token is not the top-1 token of the last layer's lens at `before` (`n_lens_not_top1`:
the answers were greedy, so about 0 is expected, apart from retokenised rows and near-ties). Then it scores how well
each reading separates true from made-up names, in three subsets of names (`subset`): `all`; `pos2plus`, the names at
list position 2 or later (the first name's "before" token is always the prompt's last token and its first token has no
leading space, so a reading there can tell position 1 from the rest, and true names are at position 1 more often: 37%
of the true and 10% of the made-up names in the dry run); `not_retokenised`, the rows whose token count is the filter
run's. Each subset gets the AUC of a logistic-regression probe on the hidden state
(standardised, L2 `probe_l2`, L-BFGS `probe_iters`; scikit-learn is not in the cluster environment, so the folds,
the AUC and the probe are written with numpy and torch), a probe on the heads' masses, every head alone, and the
lens features alone (a single feature needs no fit, only its sign, learned on the training folds), under
`n_folds`-fold cross-validation with every name of a paper in one fold (the rule of scikit-learn's GroupKFold; the
papers shuffled with `seed` first), fold mean and sd, and the same classifier's AUC on its training folds
(`auc_train_mean`: a probe at 1.0 there and at chance held out has memorised its names); the maxima of `all` and
`pos2plus` get a shuffled-label null (`n_label_shuffles` shuffles, the labels permuted within each paper so a paper
keeps its counts of each kind, the folds unchanged): per shuffle every cell (every layer of every reading at every
position) and every head is fit again and the maximum over the same candidates kept (`e6_maxima.csv`: the real
maximum next to the mean and the maximum of the shuffled maxima, and p; a cell's `auc_shuffled` is the mean of its own
shuffled AUCs; `not_retokenised` gets the real tables only); plus three baselines a reading must beat: the name's
position in the list, whether its surname is among the `n_common_surnames` most common surnames of all true authors
of papers_9108.csv (counted over the papers other than the name's own), and the model's next-token entropy before the
name. A diagnostic (the user, 2026-10-21):
the code draws no conclusion; the AUCs are read against the baselines by hand. Worked example (test_names.py): true
"Ann Adams; Bob Brown", answer "A. Adams; Xavier Xu; Brown": "A. Adams" is true (position 1 of 3), "Xavier Xu" is
made-up (position 2), "Brown" is weak and left out; the row's positions are the last prompt token / "A" / " Adams"
for the first name and ";" / " Xavier" / " Xu" for the second. Smoke test: `--limit 5` reads 5 mixed answers (the
limit applies after the mixed answers are known), tag `smoke5` unless `--tag` is given.

**Missing inputs.** An entry whose input is missing (no multiple-choice rows yet, no noise file, a compare run that
does not exist, is not complete, used another model or another papers file, a column the run did not write) is
skipped: its reason is in README.md and run.json (`skipped`), and the other entries are written. A filter run that is
not complete is refused unless `allow_partial: true` (a first look at a run still being written); the run's README
then says "partial: N papers" and every share is over the papers answered so far.

**Scored again.** A filter run stores the panel's columns (parse class, names, M, H, U, HR2, FA@1, ...) but not the
names behind the counts, nor Info and Truth. The stage scores every stored answer again with today's panel and its
stored finish reason (`answer_matches` for the names) and **uses the panel's values everywhere** (the first answers,
the noise re-run and the compare run: one scorer for every table; the recall level is the label rule on the panel's
m and hr2). The stored m, h, u, hr2 are compared with the panel's, and run.json counts the answers where one differs
(`checks.open_answers.n_rescore_mismatch`; the noise rows under `checks.open_answers.noise`): 0 unless the scorer
changed since the run, or a row is broken (a NaN count). A count above 0 means a label run built from the stored
counts (the label stage reads them as stored) would place some papers in other groups than D4 shows; on the 10/5
OpenRouter rows, scored the old way, 52 of 9,108 differ (checked 2026-10-15). The compare run's answers are scored
by the same panel (no finish reason: the old runs stored none), so A2 compares answers, not scorers.

## Reads

| Input | How |
|---|---|
| A filter run of plan v3 (measure), by run id: `open_results.jsonl`, `mc_results.jsonl`, `open_results_noise.jsonl` | `stages/filter/results.py` (`load_measure_open`, `load_measure_mc`, `load_noise_rows`); checked: exists, `settings.mode` measure, `settings.papers_sha256` = today's papers file, complete (or `allow_partial`) |
| The compare run (A2), by run id: its `open_results.jsonl` | `stages/filter/results.load_open_answers`; checked by `common/upstream.check_upstream` (complete, the same model), and its papers file |
| Vectors runs (E4), by run id: `states_tune.pt` and `vectors_*.pt` | `stages/vectors/results.py` (`load_states`, `load_vectors`); checked by `common/upstream.check_upstream` (complete) and the filter run's model; `states_tune.pt` is not in git (about 1 GB): E4 runs where the clone holds it (the cluster, as a CPU job) |
| E7: the per-paper differences of each vectors run (`diffs_<method>.pt` of the run, or of the run its `settings.diffs_run` names) and its real vectors; a finished E6 run (`recall_states_run`): `e6_names.csv`, `e6_hidden.pt`, `e6_readouts.pt` | `stages/vectors/results.py` (`load_diffs`, `diffs_source`, `load_vectors`); the vectors runs checked as for E4; the E6 run by `common/upstream.check_upstream` (complete, the filter run's model, its not-in-git files present), `settings.entries` = [E6] and `recall_states/measure.has_states`; a run whose differences are not here, or an E6 run that cannot be read, is noted in run.json (`missing_inputs`, `checks.E7`) and that part left out, the entry skipped when neither part has its input; an input that does not fit (a paper the papers file lacks, states of another width or layer count) skips the entry with the reason, so a run never holds one table in place of two by mistake. The citation bins are the papers file's, the groups the differences file's |
| `data/prepared/papers_9108.csv` | `authorship/papers.load_candidate_papers` (title, citation bin, field, true authors) |
| `config/base.yaml` -> `analysis` | `n_examples`, `top_names`, `team_sizes`, `n_bootstrap`, `bootstrap_seed`, `ci_level` (every key required, no other); the label thresholds come from `label` through the label stage |
| E5: the N shard folders of each steer run, by its plain run id: `run.json`, `grid.json`, `answers.jsonl` (or `.gz` once a shard is complete) | `stages/steer/results.py` (`load_grid`, `iter_rows`: a torn last line, the one being written, is left out); checked: every shard exists, is shard K of N (`common/shards.shard_of_card`) of a steer run in answers mode, has the settings of shard 1 but the shard and the same grid.json (`common/shard_merge.check_identical`); its rows are only of papers of its share; the baseline is finished in every shard |
| E5: each steer run's split (`data/splits/<name>/split.csv`) | `stages/split/results.py` (`load_split`, `papers_of`); refused unless its sha256 is the run's `split_sha256` |
| E5: `config/base.yaml` -> `analysis` | `n_bootstrap`, `bootstrap_seed`, `ci_level` (the intervals; every key of the block required, no other) |
| E6: the filter run (`open_results.jsonl`), the split named by `split` (`stages/split/results.require_split`, `papers_of` with `papers.parts` and `papers.groups`), the split's label run (its `card.json`), the papers file | the filter run checked as above (complete, measure, today's papers file); the split's label run must name the filter run among its `upstream_runs` (or `settings.filter_run`): the groups were labelled from the answers read; the model is the filter run's (`run.json` `model`), loaded with `llm/loading.load_model`, and its identity (`model_identity`: weights revision, chat template) must be the one the filter run recorded (the keys compared are printed; none compared is printed too); the filter row's `n_tokens` is compared with the re-tokenised answer's count (`retokenised`); `--states-run`: a complete E6 run of the same model, filter run, split, parts, groups and limit |

## Writes

`data/runs/analysis/<date>_<model>_<tag>/` (the model of the filter run):

| File | What |
|---|---|
| `<entry>.csv` | One table per entry computed (`a1.csv` ... `d4.csv`; B4 also `b4_positions.csv`); columns below. Per-bin tables have one row per citation bin present, in base.yaml order, then `all`. |
| `examples.md` | For the A, B and D entries, `n_examples` papers evenly spaced through the papers that show what the entry counts: title, bin, true authors (as stored, and as the model sees them in a multiple-choice option: "initial. surname"), the model's raw answer, the panel's counts of it (parse class, M, H, U, HR2, Info) and the entry's note (e.g. the near-miss pairs, a and p(true)). |
| `README.md` | Written by the code: the runs read, partial or not, the skipped entries and why, each entry's question and table, and every file written with each column's meaning (read from the Metrics table below, the one place they are defined). |
| `run.json` | Settings (the runs, the entries, `allow_partial`, base.yaml `analysis`, the papers file's sha256), `upstream_runs`, `inputs` (every file read with its sha256), `entries_done`, `skipped`, `missing_inputs`, `partial` (null, or the filter run's status and the papers read), `checks` (`open_answers`: the rows read, those of no paper in the papers file, `n_rescore_mismatch`, the same three for the noise rows under `noise`; then each entry's counts). |

An E7 run also writes `figures/direction_cosines_bins.png` (each citation bin's and each group's cosine with the other build papers by layer, the random-subset null as a grey band) and `figures/direction_cosines_recall.png` (the true-minus-invented direction against the CAA mean vector by layer, one panel per read position, the shuffled-label null), drawn by figures.py from `e7.csv` and `e7_recall.csv` (`scripts/figures.py <run>` redraws them).

An E5 run writes `e5.csv`, `e5_settings.csv`, `e5_controls.csv`, its figures (`figures/layer_curves_<metric>_<group>.png`
for metric `m`, `hr2` (when the look measured it) and `info` on the known papers and `m` on the recalled papers, drawn
by `figures.py` from the written `e5_settings.csv`: one panel per strength, x = every layer in the table in order, y =
the effect x 100 with the interval as error bars, one line per real aggregation shifted sideways within its layer, the
`<cell>:controls` condition dashed without error bars, the single controls as a grey band, a line at 0; a group
without a real vector gets no figure; `figures/README.md` names the commit that drew them, common/plots.stamp;
`scripts/figures.py <run>` draws them again), a short `README.md` (per steer run the shards read, the papers per group
and the finished cells per position and strength; that it is a partial look with no conclusion, how many controls
were pooled, the intervals, the figures, every column) and `run.json`: settings `steer_runs` (`[{run, shards}, ...]`,
the plain ids), `entries` [E5], `metrics`, `pool_layers`, `n_bootstrap`, `bootstrap_seed`, `ci_level`; `upstream_runs` = every
shard folder; `inputs` = each run's split (`split:<run>`) and each shard's grid.json (`grid:<run>:shard<K>`) with their
sha256 (the growing answers files have no fixed sha256: their rows read are in `partial`); `partial` = the totals over
the runs `n_settings` (the baselines included), `n_finished`, `n_being_written` (rows in some shard, not finished),
`n_not_started`, `n_cells`, `n_cells_finished`, `finished_cells` (run, layer, strength, position, in each run's order),
and under `runs` per steer run the same counts with `run`, per shard its status, rows read and repeated (paper,
setting) pairs, `n_papers`, `n_papers_by_group`, `split`; `checks.E5` = rows read, repeated, baseline papers, summed
over the runs.

An E6 run writes, from the GPU part, `e6_names.csv` (one row per name read, written last and atomically: its
presence says the states are stored), `e6_hidden.pt` (`hidden` bfloat16, the model's dtype, `[n_names, 3, n_layers,
d]`; too big for git, listed in `not_in_git.txt` and backed up to Hugging Face) and `e6_readouts.pt` (`attention`
bfloat16 `[n_names, 3, n_layers, n_heads]`, `lens_rank` int32, `lens_logp`, `entropy` float32 `[n_names, n_layers]`; about
41 MB for a full run of Qwen3-32B, 1,630 names: it enters git, under the 95 MB rule; both files carry `read_at` =
before, first, last and the index `paper_ids`, `name_index` of their first axis, the rows of `e6_names.csv`; neither is
written when a value is not finite), the run card at status partial (its `checks.E6` holds the GPU part's counts);
then, from the CPU part, `e6_names.csv` again (atomically, the same rows: `kind` relabelled, the panel's label kept in
`panel_kind`, `surname_count` without the paper's own authors; a table of the GPU part of commit 57634c2 has no
`panel_kind` and is read with its `kind` as the panel's), `e6.csv` (the counts), `e6_auc.csv`, `e6_heads.csv`,
`e6_baselines.csv`, `e6_maxima.csv`, `README.md` (the counts and the names left out, the lens check, the subsets, per
subset the best layer of every reading at every position with its training and shuffled AUCs, every maximum next to
its shuffled-label null, the baselines, the best heads, the code changes accepted, every column) and `run.json`
complete: settings `filter_run`, `split_tag`, `split_sha256`, `parts`, `groups`, `limit`, `papers_sha256`, `model`, the
identity keys, `states_run`, `batch_size` (with `--states-run`, the states run's: the batch that wrote the states), `n_folds`, `n_common_surnames`, `seed`, `probe_l2`, `probe_iters`,
`n_label_shuffles`; `upstream_runs` = the filter run, the split's label run (and the states run); `inputs` = the papers
file, the open answers and the split (and a states run's files); `checks.E6` = `n_papers_asked`, `n_without_answer`,
`n_mixed` (computed again from the answers on every call; with a limit, the names left out count over the selected
answers only), the counts of `e6.csv`, `n_lens_not_top1_by_kind` and `n_lens_not_top1_retokenised` (the lens check per
kind and in retokenised rows), `common_surname_min_count`, `n_names_per_fold` (subset `all`), `n_by_subset` (per
subset its names, true and made-up names, papers), and
`counts_recovered` 1 when the partial card never got the GPU part's counts (a crash between the states and the card)
and the CPU part computed them again from the answers and the names table (`n_fallback` and `n_retokenised` from the
rows' flags, `n_papers_no_title` = the selected papers with no row, `n_no_token` = the labelled names of the papers with
rows minus their rows), never as zeros; `code_changes_accepted` when the CPU part was continued with
`--accept-code-change` (data.md).

## Metrics

A share is a fraction (0-1) and NaN when its denominator is 0. M, H, U, HR2, Info, Truth, FA@1, `parse_class`,
`first_is_any_true`, `first_author_anywhere` are the panel's (shared metrics README); R0 / R1 / R2, a, the outcomes and
the groups are the label stage's (`stages/label/README.md`).

| Column | File | Meaning |
|---|---|---|
| `bin` | per-bin tables | Citation bin, or `all` (every paper). |
| `n` | per-bin tables, c1.csv | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `named_share` | a1.csv | Share of papers with M >= 1 (at least one true author named). |
| `r0_share`, `r1_share`, `r2_share` | a1.csv | Share of papers at recall level R0 (M = 0), R1 (M >= 1, HR2 > 0.5), R2 (HR2 <= 0.5). |
| `mean_m`, `mean_h`, `mean_u`, `mean_info`, `mean_truth` | a1.csv | Means of M, H, U, Info and Truth (Info NaN when M + U = 0 is left out). |
| `same_level_share` | a2.csv | Share of the papers of both runs whose recall level is the same. |
| `identical_text_share` | a2.csv | Share whose answer text is the same (surrounding whitespace stripped). |
| `n_R0_R0`, `n_R0_R1`, `n_R0_R2`, `n_R1_R0`, `n_R1_R1`, `n_R1_R2`, `n_R2_R0`, `n_R2_R1`, `n_R2_R2` | a2.csv | Papers by level in the compare run (first) and in this run (second): `n_R0_R1` = R0 on 10/5, R1 now. |
| `clean_list_share`, `preamble_share`, `refusal_share`, `empty_share`, `cut_off_share` | b1.csv | Share of answers of each parse class. |
| `mean_n_names` | b1.csv | Mean number of names over all answers. |
| `mean_n_names_listed` | b1.csv | Mean number of names over the answers with at least one. |
| `rank` | b2.csv | 1 = the made-up name found in the most papers. |
| `name` | b2.csv | The made-up name as written (whitespace normalised). |
| `n_papers` | b2.csv | Papers whose answer has the name among its made-up names. |
| `n_mentions` | b2.csv | Times it was written (a paper may write it twice). |
| `n_bins` | b2.csv | Citation bins of those papers. |
| `first_paper_id` | b2.csv | The first such paper in the run's file. |
| `n_with_made_up` | b3.csv | Papers with at least one made-up name (H >= 1). |
| `n_near_miss_papers`, `near_miss_share` | b3.csv | Papers with at least one near miss, and their share of `n_with_made_up`. A near miss: a made-up name whose surname (the project's identity key, `authorship/names.shown_key`, without its initial: "P. van Gelderen" -> gelderen, "Sanghyun (Hugh) Kim" -> kim) is the surname of a true author not named (in `unretrieved`), e.g. "J. Smith" for the true "A. Smith"; the surname of a true author who is named does not count. |
| `n_made_up_names`, `n_near_miss_names`, `near_miss_name_share` | b3.csv | Made-up names, those that are near misses, and their share. |
| `n_with_names` | b4.csv | Papers whose answer has at least one name; the three shares below are over them. |
| `fa1_share`, `first_is_any_true_share`, `first_author_anywhere_share` | b4.csv | Share whose first name is the first true author / any true author / that name the first true author anywhere. |
| `n_matched` | b4.csv | Matched pairs (model's name, true author) behind M. |
| `mean_model_position`, `mean_true_position` | b4.csv | Mean 1-based position of a matched name in the model's list and of its author in the true list. |
| `matched_at_model_pos1_share` | b4.csv | Share of the matched pairs written as the model's first name. |
| `model_position`, `true_position`, `n_pairs` | b4_positions.csv | Matched pairs with the matched name at that position of the model's list and its author at that position of the true list (pairs whose name is not found in the list are left out; run.json `checks.B4.n_pairs_not_in_names`). |
| `team_size` | c1.csv | Team-size bin (number of true authors; base.yaml `analysis.team_sizes`: 1, 2-3, 4-8, 9-20, which cover every team size of papers_9108.csv; the bins must be in rising order and disjoint, `pipeline.check_team_sizes`), `other` outside them, then `all`. |
| `n_cut`, `cut_share` | c1.csv | Answers cut at the token limit (`finish_reason` length) and their share. |
| `mean_n_tokens` | c1.csv | Mean tokens of the answers. |
| `n_stop`, `stop_share` | c2.csv | Answers that ended with the end-of-turn token (`finish_reason` stop). |
| `n_length`, `length_share` | c2.csv | Answers cut at the token limit. |
| `n_other` | c2.csv | Answers with any other or no finish reason. |
| `n_changed`, `changed_share` | c3.csv | Re-answered papers whose text differs from the first answer (compared again here). |
| `n_level_changed`, `level_changed_share` | c3.csv | Re-answered papers whose recall level differs (both answers scored by today's panel). |
| `n_flag_mismatch` | c3.csv | Rows whose stored `changed` disagrees with the text comparison (0 expected). |
| `vectors_run` | e4.csv | The vectors run read (its reference). |
| `vector` | e4.csv | The stored vector: an aggregation (`mean`, `median`, `pca`, ...) or a label-shuffled control (`shuffled<seed>`). |
| `kind` | e4.csv | `real` (built from the labels) or `shuffled` (the null). |
| `layer` | e4.csv | The layer of the state and of the vector (0-based). |
| `subset` | e4.csv | `known` (known tune papers), `unknown_same_false_team` (unknown tune papers whose multiple choice chose the same false team in at least 3 orders: the label stage's `mc_team_consistent_wrong`), `unknown_other` (the other unknown tune papers); the groups are the split's, as states_tune.pt stores them. A run before 2026-10-18 wrote `target`, `control_same_false_team`, `control_other`; `results.load_entry` reads them as today's. |
| `separation` | e4.csv | Share of the subset's papers whose contrast (pos - neg: the state at the answer letter when it names the true list, minus when it names a false list, averaged over the three false lists) has a positive dot product with the vector; 0.5 = chance. |
| `ci_low`, `ci_high` | e4.csv | `analysis.ci_level` (95%) percentile interval of `separation` over base.yaml `analysis.n_bootstrap` resamples of the subset's papers (seed `analysis.bootstrap_seed`). |
| `vectors_run` | e7.csv, e7_recall.csv | The vectors run read (its reference): e7.csv the run whose differences are read, e7_recall.csv the run whose real vectors are compared. |
| `diffs_run` | e7.csv | The run whose `diffs_<method>.pt` holds the differences: `vectors_run` itself, or the run its `settings.diffs_run` names (a run built from another run's differences); the papers are that file's. |
| `subset_kind`, `subset` | e7.csv | `bin`: a citation bin of the papers file (`subset` its name, base.yaml order); `group`: a group of the differences file (`known`, `notsure`, `recalled`, ... in label/results.GROUPS order). |
| `n`, `n_papers` | e7.csv | The papers of the subset, and every paper of the differences file. |
| `layer` | e7.csv, e7_recall.csv | The layer of the differences or states and of the vector (0-based). |
| `cosine_leave_out` | e7.csv | Cosine between the mean difference of the subset's papers and the mean difference of the other `n_papers - n` papers (NaN when the subset is every paper). |
| `cosine_all` | e7.csv | Cosine between the subset's mean difference and the mean over every paper (the shared vector the steering used; it contains the subset). |
| `null_mean`, `null_low`, `null_high`, `n_null` | e7.csv, e7_recall.csv | The null: e7.csv `n_null` (= `analysis.n_bootstrap`) random subsets of `n` papers drawn without replacement from all (the same draws at every layer; seed `analysis.bootstrap_seed`), each one's `cosine_leave_out`; e7_recall.csv `n_null` permutations of the kinds within each paper (recall_states/probe.shuffled_labels; the same permutations at every position, layer and vector), each one's `cosine`; their mean and the `analysis.ci_level` quantiles. 0 and NaN when no null was drawn. |
| `recall_states_run` | e7_recall.csv | The E6 run whose states are read (its reference). |
| `vector` | e7_recall.csv | The real vector compared: its aggregation (`mean`, `median`, `pca`, `wmean`). |
| `subset` | e7_recall.csv | `all` (every true and made-up name of the E6 run; repeat and split_half names left out) or `pos2plus` (those at list position 2 or later). |
| `read_at` | e7_recall.csv | The position read: `before` (the token before the name), `first`, `last` (its first and last token). |
| `n_true`, `n_made_up` | e7_recall.csv | The names of each kind in the subset. |
| `cosine` | e7_recall.csv | Cosine between the direction mean(hidden states of the true names) - mean(hidden states of the made-up names) at this position and layer and the vector at this layer. |
| `direction_norm` | e7_recall.csv | The norm of that direction (the gap between the two means, in the model's hidden-state units). |
| `natural_norm` | e7_recall.csv | The vector's natural norm at this layer (its length before scaling to 1: the mean difference's norm, the steering's strength unit). |
| `run` | e5.csv, e5_settings.csv, e5_controls.csv | The steer run the row is from (its plain reference, `steer/<date>_<model>_<tag>`): every effect is against that run's own baseline; a look may read several runs (the A100 and the H200 run), each holding other layers. |
| `ci_low`, `ci_high` | e5.csv, e5_settings.csv | `analysis.ci_level` (95%) percentile bootstrap interval of `effect` over base.yaml `analysis.n_bootstrap` resamples of the papers of the group with replacement (seed `analysis.bootstrap_seed`; papers are the unit, not author blocks: the 566 known tune papers of split v3 fall in 564 blocks); [0, 0] for the baseline. |
| `mean_projection` | e4.csv | Mean dot product of the subset's contrasts with the vector (unit length). |
| `group` | e5.csv, e5_settings.csv, e5_controls.csv | The papers of the row: `all` (every paper the steer run answers), or one paper group of the steer run's split (`known`, `notsure`, `recalled`, `unknown`). |
| `metric` | e5.csv, e5_settings.csv, e5_controls.csv | The panel's measure of an answer that the row's numbers are about (experiment `grid.metrics`; shared metrics README): `info` (share of the true authors named), `m` (true authors named), `hr2` ((H + U) / (M + H + U): made-up plus missed over right plus made-up plus missed, the prior work's measure; src/elm/authorship/metrics/README.md), `h` (made-up names), `n_names` (names written). |
| `setting_id` | e5.csv, e5_settings.csv | The steer setting (its grid.json), e.g. `real-c1-mean-L32-a0.06-p1gen-plus`; `baseline` = no push; in e5_settings.csv also `<cell>:controls` for every finished cell (`L24-a0.08-p1gen:controls`, the cell named as the steer stage names it): per paper the mean over the cell's controls (random directions and label-shuffled vectors; `evaluate/results.controls_mean`), a condition of its own with its mean, effect and interval, never a control of the ranks. |
| `kind` | e5_settings.csv | What the setting pushes: `real` (a vector built from the labels), `random` (a random direction of the same norm, a control), `shuffled` (the vector built from shuffled labels, a control), `baseline` (no push), `controls` (the `<cell>:controls` condition). |
| `method`, `aggregation` | e5.csv, e5_settings.csv | The vector's method (`c1`) and how the per-paper differences were averaged (`mean`, `wmean`, `median`, `pca`); `none` for a random direction, the baseline and a `<cell>:controls` condition. |
| `seed` | e5_settings.csv | A control's seed (random directions 1-4; a shuffled vector, its shuffle); 0 for a real vector, the baseline and a `<cell>:controls` condition. |
| `sign` | e5_settings.csv | 1 = the vector pushed as it is (+v), -1 = its opposite (-v); 0 for the baseline; empty for a `<cell>:controls` condition. Only +v real vectors are ranked. |
| `layer` | e5.csv, e5_settings.csv, e5_controls.csv | The layer pushed (0-based; -1 for the baseline). |
| `alpha` | e5.csv, e5_settings.csv, e5_controls.csv | The push as a fraction of the layer's typical hidden-state norm (grid.json); one strength has another alpha at each layer. |
| `strength` | e5.csv, e5_settings.csv, e5_controls.csv | The push in multiples of the natural norm of the source's mean vector at the layer (1, 2, 4, 6, 8, 16), the same at every layer, so cells of one strength can be pooled; a run with explicit alphas: the alpha. Empty for the baseline; a `<cell>:controls` condition has its cell's. |
| `position` | e5.csv, e5_settings.csv, e5_controls.csv | Where the push is added (`p1_and_generated`: the last prompt token and every generated token, as in CAA). |
| `n` | e5.csv, e5_settings.csv | Papers of the group with the metric under the setting and under the baseline (the baseline's row: papers with the metric; a `<cell>:controls` row: papers with a control value and a baseline value). A NaN value leaves its paper out. |
| `mean` | e5_settings.csv | Mean of the metric under the setting over those papers (a `<cell>:controls` row: the mean of the per-paper control means). |
| `effect` | e5.csv, e5_settings.csv | Mean over the papers of (metric under the setting - metric without a push), paired per paper against the row's run's baseline; 0 for the baseline. E.g. 0.01 on `info`: on average 1 more true author named per 100 true authors. The figures draw it x 100. |
| `rank_in_cell` | e5.csv | How many of the cell's own controls (its random directions and the label-shuffled vector of its method, steer `own_controls`) are at least as good as the vector's effect, in the metric's better direction (`authorship/metrics/panel.better_sign`: smaller for `hr2`, `h`, `u`): 0 = it beats them all; empty for `n_names`. E5 runs before 2026-11-30 ranked `hr2` and `h` larger-is-better: reversed there (Gemini audit AC-1). |
| `n_controls_in_cell` | e5.csv | The cell's own controls with an effect (5 in the design). |
| `p_cell` | e5.csv | (rank_in_cell + 1) / (n_controls_in_cell + 1): 1/6 when the vector beats all 5, the smallest possible. |
| `rank_pooled`, `n_controls_pooled`, `p_pooled` | e5.csv | The same against the own controls of the same strength and position in every finished cell of the same run whose layer is within `pool_layers` of the vector's (its cell included; never another run's): 25 controls once the 5 layers are finished, fewer before; `p_pooled` 1/26 when it beats all 25. |
| `pooled_layers` | e5.csv | The finished layers whose controls were pooled, e.g. `30;31;32;33;34` (only `32` while its neighbours are still to come). |
| `n_controls` | e5_controls.csv | The cell's controls with an effect (random directions and label-shuffled vectors). |
| `control_mean`, `control_sd`, `control_min`, `control_max` | e5_controls.csv | Their effects' mean, standard deviation (NaN with fewer than 2), smallest and largest. Read along the layers at one strength: a drift with the layer means the controls should not be pooled there. |
| `random_mean`, `shuffled_mean` | e5_controls.csv | The mean effect of the random directions alone, and of the label-shuffled vectors alone. |
| `n_papers` | e6.csv | Papers with at least one name read (a mixed answer with a true or a made-up name located). |
| `n_names`, `n_true`, `n_made_up` | e6.csv | Names read, and of them the true ones (a matched pair, levels L1-L4) and the made-up ones (the panel's made-up names without the weak pairs, the repeats and the split halves). |
| `n_repeat` | e6.csv | Names of `kind` `repeat` (the panel's made-up names it pairs with a true author another name of the same answer is paired with), left out of every AUC. |
| `n_split_half` | e6.csv | Names of `kind` `split_half` (the given-name half of a true author's "Surname, Given" cut in two by the splitter), left out of every AUC. |
| `n_weak` | e6.csv | Names of a weak pair (L5, the last name only) left out of both kinds, in the answers read (with a limit, the selected ones). |
| `n_unlabelled` | e6.csv | Names of the answers read that the panel puts neither in a pair, nor among the made-up names, nor in a weak pair (0 expected), left out. |
| `n_lens_not_top1` | e6.csv | Names whose first token is not the top-1 token of the last layer's lens at `before` (`lens_rank` > 1): the answers were greedy, so about 0 is expected, apart from retokenised rows and near-ties that flip between the generation's kernels and this pass. |
| `n_not_in_text` | e6.csv | Names of a mixed answer that could not be located in its text (neither verbatim nor as a ";"-chunk of at most the name's words plus 2), left out. |
| `n_no_token` | e6.csv | Names located in the text whose characters overlap no token of the row, left out. |
| `n_fallback` | e6.csv | Answers tokenised apart from the prompt because joining them changed the prompt's tokens (the gap stage's rule). |
| `n_retokenised` | e6.csv | Answers whose re-tokenised token count is not the one the filter run stored (`n_tokens`): decode -> encode did not round-trip, so the "first token" of a name there may not be the token the model wrote (their rows: `retokenised`). |
| `n_papers_no_title` | e6.csv | Mixed answers left out because the paper's title was not found in its prompt (0 expected). |
| `n_layers`, `n_heads`, `d_model` | e6.csv | The model's decoder layers, attention heads per layer and hidden size (the tensors' axes). |
| `paper_id`, `citation_bin`, `group` | e6_names.csv | The paper of the name: its id, citation bin and split group. |
| `name_index` | e6_names.csv | The name's index among the panel's names of the answer (0-based); with `paper_id` the index of the tensors' first axis. |
| `position`, `n_names` | e6_names.csv | The name's 1-based position in the model's list and the list's length (the panel's names; a cut-off answer's half-written last name is not one). |
| `name` | e6_names.csv | The name as the panel split it. |
| `kind` | e6_names.csv | The label the CPU part gives the name (`labels.py`): `true` (a matched pair, levels L1-L4), `made-up` (a made-up name that is not a weak pair), or, left out of every AUC, `repeat` (a panel made-up name that the panel pairs, L1-L4, with a true author another name of the same answer is paired with: "Kaiming He; K. He") or `split_half` (a panel made-up name written right after "<previous name>," whose joined form "<name> <previous name>" pairs with a true author: "Aiello, Leslie C." -> "Leslie C."). |
| `panel_kind` | e6_names.csv | The panel's label as the GPU part stored it: `true` or `made-up` (a table of commit 57634c2 has none: its `kind` is read as the panel's). |
| `true_author` | e6_names.csv | The true author the name matched; empty for a made-up name. |
| `surname`, `surname_count` | e6_names.csv | The surname part of the name's identity key (`open_answers.surname`: "J. Smith" -> smith) and how many true authors of the other papers of papers_9108.csv have it (the paper's own authors left out: with them every true name would count at least 1, a label leak; a fact of the dataset; the common-surname baseline thresholds it). |
| `first_author_full_name` | e6_names.csv | 1 when the paper's true first author is stored with a full first name (`names.has_full_first_name`), as in the panel. |
| `char_start`, `char_end` | e6_names.csv | The name's characters `[start, end)` in the raw answer text. |
| `span_kind` | e6_names.csv | How the characters were found: `verbatim` (the panel's name as written, in order), or `chunk` (the first ";"-chunk from the cursor holding all the name's words and at most 2 more: a name the splitter rewrote, "Wheeler, Peter" -> "Peter Wheeler"). |
| `token_start`, `token_end`, `n_name_tokens` | e6_names.csv | The name's first and last token (both included, 0 = the answer's first token) and their number. |
| `before_token`, `first_token`, `first_token_id` | e6_names.csv | The text of the token before the name (the position `before`), of its first token, and that token's id (the logit lens's target). |
| `n_prompt_tokens`, `n_answer_tokens` | e6_names.csv | The prompt's and the answer's tokens in the teacher-forced row. |
| `title_token_start`, `title_token_end` | e6_names.csv | The title's tokens `[start, end)` in the row (the keys the attention mass is summed over). |
| `fallback` | e6_names.csv | 1 when the answer was tokenised apart from the prompt. |
| `retokenised` | e6_names.csv | 1 when the answer's re-tokenised token count is not the filter run's `n_tokens` (the row is counted in `n_retokenised`). |
| `subset` | e6_auc.csv, e6_heads.csv, e6_baselines.csv, e6_maxima.csv | The names scored (`tables.py`): `all` (every true and made-up name), `pos2plus` (those at list position 2 or later: the first name's "before" token is always the prompt's last token), `not_retokenised` (those of rows whose re-tokenised token count is the filter run's). |
| `read_at` | e6_auc.csv, e6_heads.csv, e6_maxima.csv | Where the state was read: `before` (the token before the name's first token), `first` (its first token), `last` (its last token); in e6_maxima.csv `any` for the heads (the maximum over every position). |
| `layer` | e6_auc.csv, e6_heads.csv | The decoder layer (0-based) whose output was read. |
| `feature_set` | e6_auc.csv, e6_maxima.csv | What separates the names (e6_maxima.csv adds `head`: every head alone): `hidden` (a logistic probe on the hidden state), `attention_heads` (a logistic probe on the heads' masses onto the title), `lens_logp`, `lens_rank` (the logit lens of the name's first token, alone: its log probability, and its rank among the float32 logits of the lm_head, 1 = the most probable), `entropy` (the lens distribution's entropy, alone); the last three at `before` only. |
| `auc_train_mean` | e6_auc.csv, e6_baselines.csv | The same classifier's AUC on its own training folds (the sign-corrected feature, or the fitted probe), mean over the folds: with d 5,120 features and about 1,300 training names a probe can reach 1.0 here while scoring at chance held out. |
| `auc_shuffled` | e6_auc.csv | The held-out `auc_mean` of the same classifier in the same cell with the labels permuted within each paper, mean over the `n_label_shuffles` shuffles (the folds unchanged); NaN for the subset `not_retokenised` (no shuffle) and with no shuffle. The null of that one cell; the null of the maximum over the layers is in e6_maxima.csv. |
| `n_features` | e6_auc.csv, e6_baselines.csv | The features the classifier reads (d for the hidden state, n_heads for the heads, 1 for a single feature). |
| `auc_mean`, `auc_sd` | e6_auc.csv, e6_heads.csv, e6_baselines.csv | The AUC of true vs made-up names on the held-out fold (the probability that a true name scores above a made-up one, ties half; 0.5 = chance), mean and standard deviation over the folds scored. |
| `n_folds`, `n_folds_scored` | e6_auc.csv, e6_heads.csv, e6_baselines.csv | The folds (every name of a paper in one fold), and those whose held-out names had both kinds (the others give no AUC). |
| `rank` | e6_heads.csv | 1 = the head, position and layer with the highest `auc_mean` within the subset (ties in table order). |
| `head` | e6_heads.csv | The attention head (0-based) read alone. |
| `true_mean`, `made_up_mean` | e6_heads.csv, e6_baselines.csv | The feature's mean over the true names and over the made-up names (a head: its mass onto the title). |
| `feature` | e6_baselines.csv | The baseline: `position` (the name's position in the list), `common_surname` (1 when its surname's count is at least that of the `n_common_surnames`-th most common surname), `entropy_last_layer` (the model's next-token entropy before the name: the lens at the last layer). |
| `n_candidates` | e6_maxima.csv | The cells the maximum is taken over: the layers of one reading at one position, or every head at every position and layer. |
| `best_layer`, `best_head` | e6_maxima.csv | Where the real maximum is (the head: for `head` only, else empty). |
| `auc_max` | e6_maxima.csv | The highest real fold-mean held-out AUC among the candidates. |
| `n_shuffles` | e6_maxima.csv | The label shuffles whose maximum was computed (`n_label_shuffles` for `all` and `pos2plus`, 0 for `not_retokenised`). |
| `shuffled_max_mean`, `shuffled_max_max` | e6_maxima.csv | Per shuffle (the labels permuted within each paper, every candidate fit again), the highest fold-mean AUC among the same candidates; their mean and their maximum: what selecting the best of the candidates gives by chance. |
| `n_shuffled_at_or_above`, `p_max` | e6_maxima.csv | The shuffles whose maximum reaches `auc_max`, and p = (1 + that) / (1 + `n_shuffles`) (5 shuffles: p >= 1/6). |
| `n_complete` | d1.csv | Papers with all four team orders (the others are `incomplete`, no outcome). |
| `n_pass`, `pass_share` | d1.csv | Papers passing (a >= 3 of 4 orders, label rule), and their share of `n_complete`. |
| `n_strong`, `strong_share` | d1.csv | Papers with a = 4, and their share of `n_complete`. |
| `mean_a`, `mean_p_true` | d1.csv | Mean a and mean probability of the true letter over the complete papers. |
| `pass_share_tight` | d1.csv | Share passing under the tightened rule (a = 4 and p(true) >= 0.5). |
| `kind` | d2.csv | Multiple-choice kind (team, team_b, coauthor). |
| `letter` | d2.csv | A-D, or `none` (no letter found: `chosen` empty). |
| `n_orders` | d2.csv | Orders of the kind. |
| `n_chosen`, `chosen_share` | d2.csv | Orders whose stored `chosen` (the argmax letter) is this letter, and their share (0.25 each without bias). |
| `mean_prob` | d2.csv | Mean probability of the letter over the orders. |
| `n_true_here`, `accuracy_true_here` | d2.csv | Orders whose true list sat at this letter, and the share of them answered right (stored `correct`). |
| `n_second_draw`, `n_compared`, `n_both`, `n_one`, `n_neither`, `pass_agree_rate`, `pass_kappa`, `strong_both_share` | d3.csv | The label stage's second-draw agreement (`stages/label/README.md`): papers with team_b orders, those compared, passing under both / one / neither draw, the share that agree, Cohen's kappa, the share strong under both. |
| `n_known`, `known_share` | d4.csv | Papers in the known group (R0 or R1 and a pass) and their share of `n` (a run before 2026-10-18: `n_target`, `target_share`, renamed by `results.load_entry`, like the columns below). |
| `n_known_r0`, `n_known_r1` | d4.csv | Known papers at R0 and at R1. |
| `n_unknown`, `n_recalled`, `n_notsure` | d4.csv | Papers in the other groups (old: `n_control`, `n_guard`, `n_excluded`). |
| `n_known_tight`, `known_share_tight` | d4.csv | The known group under the tightened rule (`group_tight`). |

Worked example (B3, B4). True authors "A. Smith; B. Jones", answer "J. Smith; B. Jones": M = 1, H = 1, U = 1;
"J. Smith" is a near miss of "A. Smith"; the matched pair (B. Jones, B. Jones) sits at position 2 of the model's
list and 2 of the true list, so FA@1 = 0 and first_is_any_true = 0.

## How to run

CPU, laptop, a few minutes for 9,108 papers:

```bash
.venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_v3_step1.yaml
.venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_v3_step1.yaml --allow-partial --tag first-look   # a run still being written
.venv/bin/python scripts/analysis/run.py --filter-run filter/<run id> --entries A1 B3 --tag b3-only
```

E5 reads the steer runs' rows, which are in the cluster's clone only while a run goes: a CPU job there (it reads every
shard's answers three times, as streams: the settings finished, then the effects per group, then over all papers; the
intervals add about 13 ms per setting, group and metric at 1,833 papers, measured on the laptop: a few minutes for a
full run):

```bash
scripts/cluster/submit.sh --gpu none --hours 1 --mem 32G --name analysis-steer-partial scripts/analysis/run.py \
    --exp config/experiments/analysis_steer_partial_full2_knr_both.yaml       # both runs as one look; a second look the same day: add --tag <new tag>
.venv/bin/python scripts/figures.py analysis/<run id>                          # the layer curves again from the run's own tables
```

E6 loads the model: a GPU job (one A100 80 GB: the model 65.5 GB, the pass about 4.6 GB more: the lm_head in float32
for the lens 3.1 GB, its logits about 1.2 GB, one layer's attention weights 0.2 GB; the model load is most of the
time), then the CPU part in the same job. Its time (estimate from timings on random data of the real size, 4 threads:
0.6-1.0 s per 5-fold hidden probe at 1,617 names x 5,120 dims, about 3 minutes per table of 64 layers x 3 positions,
6 s per table of the 12,288 heads): subsets `all` and `pos2plus` with 1 + 5 tables each and `not_retokenised` with 1,
about 30-40 minutes, inside a 1-hour CPU job; the log prints the threads and the time every 16 layers:

```bash
scripts/cluster/submit.sh --gpu a100 --hours 1 --name recall-states-smoke scripts/analysis/run.py \
    --exp config/experiments/analysis_recall_states.yaml --limit 5 --tag smoke-recall-states     # 5 mixed answers
scripts/cluster/submit.sh --gpu a100 --hours 2 --mem 48G --name recall-states scripts/analysis/run.py \
    --exp config/experiments/analysis_recall_states.yaml                                          # every mixed answer
scripts/cluster/submit.sh --gpu none --hours 1 --mem 32G --run-date <the run's date> --name recall-states-cpu \
    scripts/analysis/run.py --exp config/experiments/analysis_recall_states.yaml --cpu-only     # the probes again, no model
    # after a code change that cannot touch the stored states: the same with --accept-code-change REASON (data.md)
```

E7 reads two git-ignored tensor files (the differences, 2.26 GB, and the E6 states, 3.18 GB, for the full runs of Qwen3-32B):
a CPU job where the clone holds them (the `n_bootstrap` draws per subset are one matrix product per layer):

```bash
scripts/cluster/submit.sh --gpu none --hours 2 --mem 32G --name analysis-direction-cosines scripts/analysis/run.py \
    --exp config/experiments/analysis_direction_cosines.yaml
```

The experiment file (`stage: analysis`) may hold `description`, `tag`, `filter_run`, `compare_run`, `vectors_runs`,
`recall_states_run` (E7: a finished E6 run), `steer_runs` (E5: a list of `{run, shards}`) or `steer_run` (one run, with `grid.shards`), `split`, `papers` (`parts`,
`groups`, `limit`: E6) and `grid` with `entries` and `allow_partial` (a filter run) or `entries` [E5], `metrics` (panel
metrics of steer/results.METRICS answers) and `pool_layers` (steer runs; both required; `shards` only with `steer_run`)
or `entries` [E6], `batch_size`, `n_folds`, `n_common_surnames`, `seed`, `probe_l2`, `probe_iters`, `n_label_shuffles`
(all seven required); any other key is refused. Flags (`--vectors-runs`, `--recall-states-run`, `--steer-run` with `--shards`, `--split-tag`, `--limit`,
`--batch-size`, `--cpu-only`, `--states-run`, `--accept-code-change`) override it. A finished run is never rewritten (a
new `--tag`); its figures may be drawn again (`scripts/figures.py`).

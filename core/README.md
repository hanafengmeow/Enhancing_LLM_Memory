# core (package shared_core)

The core every experiment folder (registered in ../experiments.txt: gen_select/, later bipo/, iti/, ...) imports: a
one-time copy of src/elm's core, made on 2026-10-28 from origin/main fa7bad2 (src/elm unchanged since 936c648). src/elm
(version 3, CAA) is not changed by it and is never imported here; each copy changes on its own from now on
(.claude/rules/structure.md section 6).

## What it holds and why

| Part | What | Copied from |
|---|---|---|
| common/ | settings and paths (config.py: the experiment's data root, $CORE_DATA_ROOT; the registry, experiments.txt), run records (runs.py, claims.py, provenance.py, upstream.py, shards.py, files.py) | src/elm/common/ |
| common/git/ | the push of an experiment's runs (scripts/push_results.py) | src/elm/common/git/ |
| common/offsite/ | the Hugging Face backup of an experiment's data/ (scripts/backup.py, fetch.py) | src/elm/common/offsite/ |
| common/answer_runs/ | a run of answers written one batch at a time and resumable, each row checked against its step's columns, shards merged into one run (2026-11-13, for bipo's tune step) | gen_select/src/gen_select/common/ |
| llm/ | model loading, batched generation, the letter readout, the steering hook (start_positions for bipo's trainable hook), the preference loss and its pair rows (preference.py, from bipo/src/bipo/train/loss.py and batches.py on 2026-11-17, when experimental/conditioned needed them) | src/elm/llm/, bipo/ |
| authorship/ | names, the question types (mc4, open), the metric panel and its scorer; since 2026-11-30 (when starts_choice needed them) who is one person (people.py), one question's answers grouped into distinct lists (lists.py) and the numbered question (questions/numbered.py) | src/elm/authorship/, gen_select/ |
| vendor/ | the old team's splitter, matcher and metrics (MIT; never edited) | src/elm/vendor/ |
| stats/ | the paired tests over author blocks (paired.py), the rescued / lost papers (rescues.py), the random control directions (directions.py) | src/elm/stages/evaluate/stats.py, rescues.py; src/elm/stages/steer/settings.py |
| prompt.py | the open question in the chat template | src/elm/stages/filter/results.py |
| config/ | base.yaml (the sections the copied code reads, same names and values), models.yaml, prompts/ | config/ |

Why the random directions and the author-block bootstrap are here: every method's test (BiPO's first) must be judged
as CAA's test was, against the same 20 random control directions (seeds 1..20: the same seed and layer give the same
direction) and with the same paired test and interval (sign flips and a percentile bootstrap over author blocks,
rescued and lost papers), so that its result can be set next to CAA's test run on the same test papers. The CAA test's
numbers are only the proof that the copy is exact (below); nothing of the CAA test is stored here.

## File by file (src/shared_core/, sources at fa7bad2)

| File | Source | Kept, cut or changed |
|---|---|---|
| common/files.py, claims.py, upstream.py, shards.py | src/elm/common/ | whole (upstream.py: its fetch hint names core/scripts/fetch.py) |
| common/config.py | common/config.py | cut: the experiment-file keys and loaders (EXPERIMENT_KEYS, load_experiment, check_experiment), prepared_dir, splits_dir. Changed: ROOT = core/; new REPO (the repository), REGISTRY (experiments.txt), `registered_experiments()`, `use_experiment(name)` (refuses a folder not registered or without src/<name>/), `experiment()`; `data_root()` = $CORE_DATA_ROOT, else REPO/<experiment> |
| common/provenance.py | common/provenance.py | CODE_PATHS became `code_paths()` = core/, experiments.txt and the experiment's folder, each without its data/; `changes_outputs` = Python under core/src/, <exp>/src/, <exp>/scripts/, any file under core/config/ or <exp>/config/, the run's experiment file |
| common/runs.py | common/runs.py | no data/INDEX.md rebuild in write_run_card; nothing else |
| common/git/git_cli.py | src/elm/common/git/ | whole (the same lock .git/elm-publish.lock as CAA's push) |
| common/git/staging.py, publish.py | src/elm/common/git/ | the runs are <exp>/data/runs, the manifest <exp>/data/offsite.csv; no index (stage_index, the rebuild_index parameters and the index conflict handling removed); new `is_results(path)` (a path under data/ or <x>/data/); a sync that finds only another folder's results changed commits and does not push; new `commit_results` (sync's commit only, for sync.sh) |
| common/offsite/hf_store.py, manifest.py | src/elm/common/offsite/ | whole |
| common/offsite/local.py, transfer.py | src/elm/common/offsite/ | every path is <exp>/data/...; the targets are the complete runs, <exp>/data/_top and <exp>/data/inputs; a snapshot member outside <exp>/data/ is refused; the claim file is CAA's (data/cache/claims/offsite-backup.claim.json), so two backups never upload at once |
| llm/loading.py, generation.py, hooks.py, chat.py | src/elm/llm/ | whole |
| llm/batching.py | llm/batching.py lines 1-78 | the speed-test checks (lines 79-264) cut |
| llm/scoring.py | llm/scoring.py lines 1-122 | the letter readout only; the candidate log p (gap) cut |
| authorship/names.py, metrics/recall.py, panel.py, nonparametric.py, README.md (the metric definitions), questions/open.py | src/elm/authorship/ | whole (the metrics README: its vendor path names shared_core/vendor/; the margins section cut; the old-team check points to src/elm's test); added after the copy: `panel.copies` (2026-11-30, a true list that holds the same string twice: Gemini audit SC-1; used by starts_choice and experimental) |
| authorship/questions/mc4.py | mc4.py | the no-title branch of shuffle_order cut |
| authorship/papers.py | papers.py:67-82 | `load_papers(file)`: load_candidate_papers on the file given, no sampling |
| vendor/ | src/elm/vendor/ | whole, never edited |
| stats/paired.py | src/elm/stages/evaluate/stats.py | whole (one import made relative) |
| stats/rescues.py | evaluate/rescues.py | best_level; new `rescued_lost` (the two masks of rescues_table) |
| stats/directions.py | steer/settings.py | random_direction only |
| prompt.py | filter/results.py | open_prompt |
| common/answer_runs/batches.py, rows.py | gen_select/src/gen_select/common/ (2026-11-13) | whole (plan_batches, append_batches resumable by batch; check_row, checked_rows); imports made relative |
| common/tagged_runs.py | starts_choice/src/starts_choice/common/tagged_runs.py (2026-12-14) | runs_of_tag, run_of_tag (a step's one complete run of a tag, whatever its date); the refusal also names the model; also kept as a copy in analysis/src/analysis/final_answer/results.py until both folders switch |
| common/answer_runs/shard_merge.py | gen_select/src/gen_select/common/shards.py (2026-11-13) | merge_shards; the one change: the caller passes the merged run's folder (runs.new_run_dir), settings, papers, papers file and experiment file, which gen_select computed from its experiment file in answer_run.py (run_tag, base_settings, run_papers); the shard's paper split is core's shards.take_shard |
| authorship/people.py, questions/numbered.py | gen_select/src/gen_select/group/people.py, choose/numbered.py (2026-11-30) | whole, moved unchanged (numbered.py: only the first paragraph of its docstring says where it lives now) |
| authorship/lists.py | gen_select/src/gen_select/group/grouping.py (the list rule) and choose/questions/lists.py (the option text) (2026-11-30) | new file: `group_answers`, `option_text`, `LIST_RULE`, `SHOWN_JOIN`; gen_select's `group_paper` calls `group_answers` and its `list_text` calls `option_text` (check below) |
| ../scripts/push_results.py, backup.py, fetch.py | scripts/cluster/push_results.py, scripts/offsite/ | required `--experiment NAME`; push_results.py: no index, new `--commit` |

Left out: common/index, prereg, plots, polite_http, shard_merge; llm/attention, states, openrouter;
authorship/distractors, metrics/margins, questions/mc2, mc4_no_title; cli; every other stage file.

tests/ holds CAA's tests of these modules, copied with their imports moved to shared_core, plus test_measurement.py,
test_prompt.py and a test of load_papers. Cut with the code they test: 4 of test_config.py (the experiment files,
prepared_dir), 9 of test_batching.py (the speed test), 1 of test_generation.py and 6 of test_scoring.py (the
candidate log p and the name spans), 6 of test_papers.py (the candidate selection), 1 of test_mc4.py (the no-title
shuffle), 2 of test_rescues.py (the rescues table), 9 of test_settings.py (the steering grid). The tests of the parts
the copy changed (config, provenance, runs, git, offsite, push_results) were adapted to the experiment folders.

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pytest -q core/tests

An experiment's entry point calls `shared_core.common.config.use_experiment("<its folder>")` first; in a cluster job
$CORE_DATA_ROOT (set by scripts/cluster/job.sh) points at the folder's data/ in the clone.

## The measurement test

tests/test_measurement.py, on the copies in data/inputs/ (6.4 MB, manifest.csv): the Step 1 prompt byte for byte
(sha256 611c755b… of config/prompts/open_question.json at Step 1's commit cc275a7), and the 9,108 stored Step 1 greedy
answers (filter/2026-10-15_qwen3-32b_v3-measure-a100) re-scored to their stored parse_class, names, m, h, u, hr2, fa1,
first_is_any_true, exact and n_names.

## Copy check (2026-10-28, once)

    PYTHONPATH=core/src .venv/bin/python docs/runs/core_copy_check.py .

It reads CAA's stored results from data/ (not copied here) and compares the core with src/elm:

| Check | Result |
|---|---|
| (i) the open-question prompt | byte-identical to config/prompts/open_question.json at cc275a7 and at HEAD |
| (ii) the 9,108 Step 1 answers | 0 mismatches against the stored panel; the full panel and the L1-L5 match levels equal elm's on all 9,108 (pairs: L1 216, L2 2, L3 13, L3.5 107, L4 855; 1,193 true names) |
| (iii) random directions, seeds 1..20, layer 24, shape [64, 5120] | 20 of 20 equal to elm's bit for bit (sha256 of the 20 rows ece0b904…) |
| (iv) the CAA test's known M (2,274 papers, 1,520 author blocks; seed 42, 10,000 permutations, 2,000 resamples, level 0.95) | statistic 0.004837291116974494, p 0.43865613438656137, interval -0.005841321759206255 to 0.015182436095679444: bit for bit elm's, and tests.csv's to its 6 printed digits; per 100 papers +0.48 (-0.58 to +1.52), p 0.44 |
| (v) the CAA test's rescued / lost known papers | 49 / 36, rescued at L1 10, L2 1, L3 0, L4 38: equal to rescues.csv; the levels equal elm's |

## Copy check of common/answer_runs/ (2026-11-13, once)

The same two shards of a tiny-model sample run (gen_select's sample step, 3 papers, 2 samples each) merged by
gen_select's merge_shards and by core's, called with the folder, settings and papers gen_select's answer_run.py
computes: the decompressed rows the same (samples.jsonl.gz, 778 bytes; the two files were equal too, but only because
both merges compressed in one process within one second: until baa441d compress_jsonl's gzip header held the time to
the second and the temporary file's name with host and pid; since baa441d it holds neither), run.json the same but for
the times and the code and library versions, README.md the same. tests/common/answer_runs/: test_batches.py copied whole, test_rows.py's
first test copied (its reader test needs gen_select), test_shard_merge.py new (shard runs written by hand).

## Check of authorship/lists.py (2026-11-30, once)

gen_select's `group_paper` before the move against after it, on the real T = 0.7 samples of 3,829 papers (32 samples
each), with k = 32 and k = 8: 7,658 groupings, 145,038 lists, 0 different. tests/authorship/: test_people.py and
questions/test_numbered.py moved with their modules from gen_select/tests/ (imports moved to shared_core), test_lists.py
new.

## Chat templates and per-model loading rules (2026-12-16)

A model whose Hugging Face files do not load as a plain causal LM with its own chat template carries a `loading` key in
its config/models.yaml entry (shared_core.llm.loading.loading_of, every key checked; every other model loads exactly
as before). One so far: mistral-small-3.2-24b (mistralai/Mistral-Small-3.2-24B-Instruct-2506), whose repository holds
tekken.json and no tokenizer.json or chat template: model class image_text_to_text (transformers maps mistral3 only to
Mistral3ForConditionalGeneration; used on text alone: input_ids and attention_mask, logits, generate), tokenizer with
fix_mistral_regex (transformers warns the pre-tokenizer regex is wrong without it), bos / eos / pad named <s> / </s> /
<pad> (ids 1, 2, 11; unset in the files), and the template config/chat_templates/mistral_small_3_2.jinja, written here.

The template was checked id for id against Mistral's own encoding (mistral_common 1.13.1, tokenizer v11), by
docs/runs/mistral_template_check.py (its docstring has the command): on 203 real papers' open questions (our system
message and the user message, as every model gets them), the conversation with Step 1's stored answer, the prompt
alone (ending where the answer starts) and a second user turn give 0 differing ids; so do the user-only questions (the
open question's user message alone, and starts_choice's names question as choose/names.py sends it), as prompts and
with the answer; the token after an answer is </s> (id 2), a special token. mistral_common is needed only for that
check, not to load the model. Mistral's default system prompt (the repository's SYSTEM_PROMPT.txt) is not used: a
question with a system message gets ours, one without gets none, as for every model.


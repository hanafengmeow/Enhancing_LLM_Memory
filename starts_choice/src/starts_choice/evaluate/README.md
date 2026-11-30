# evaluate: the CPU step of starts_choice (parked)

**State (2026-11-30): the run refuses** (`pipeline.run_evaluate`). The answer step now stores the candidates only
(every forced-start answer with its forward score); the candidates are then judged to be author lists or not, and a
later step asks the model a numbered question over the lists, in several orders, storing the written answers raw. How
those answers are read is decided after the first look at them (the user, 2026-11-30), and the run is written then
(docs/designdoc.md, the three steps and step evaluate). The run of the design before (the answer each selector returns from each pool,
against the stored greedy answer, with a primary row for the test part; never run on test) is in git at 7957af0.

What follows describes the parts that stay, with their tests: the scoring of one answer against the true authors
(`endpoints.py`), the tables (`tables.py`) and their columns (`results.py`). They were written for pools named
`<arm>@<k>` and the selectors count, forward_sum, forward_mean and choice.

| File | What |
|---|---|
| `pipeline.py` | `run_evaluate`: refuses, with the reason (parked) |
| `endpoints.py` | one paper against its true authors: the panel of an answer, the answer a selector returns, what a pool reaches, the donor null |
| `tables.py` | the summary tables per group and citation band, with paired author-block intervals |
| `results.py` | the names, every table and column, the writer, the loaders, the run's README |

Reads: `data/inputs/<papers>` (the same file the answer runs read; its sha256 must be theirs) and, through
`answer.results.load_shards`, the answer runs tagged `<answer_tag>-s<i>of<shards>`.

Writes: `data/runs/evaluate/<date>_<model>_<tag>/` with `papers.csv`, `pools.csv`, `summary.csv`, `direct.csv`,
`coverage.csv`, `donor_null.csv`, `run.json` (the answer runs as `upstream_runs`; the primary row with its numbers as
`primary`) and `README.md`.

## Worked example (one paper)

Four true authors; the stored greedy answer is "Zed Nobody; Ann Lee" (one true author, one made-up name); the
ordinary pool's first two samples both say "Ann Lee; Bo Park", so the selector count returns that answer.

| | M | U | H | names | recall = M / (M + U) | jaccard = M / (M + U + H) |
|---|---|---|---|---|---|---|
| reference (greedy) | 1 | 3 | 1 | 2 | 1/4 = 0.25 | 1/5 = 0.20 |
| returned answer | 2 | 2 | 0 | 2 | 2/4 = 0.50 | 2/4 = 0.50 |
| returned minus reference | +1 | | -1 | 0 | +0.25 | +0.30 |

One true author recovered (Bo Park), none lost. The paper is neither rescued nor lost (the reference already named
one true author).

A true list that holds the same string twice (40 of split v3's 3,829 test papers, 8 of its 1,833 tune papers): each
copy is one true author, as in the shared panel. True list "Wei Wang; Wei Wang; Bo Li" and the answer "Wei Wang; Wei
Wang": M 2, U 1, recall 2/3. M + U is always the number of true authors. A pool counts, for each duplicated name, the
most copies that any one of its answers names, and adds these over the names: true list "X; X; Y; Y" (9 of the test
papers hold two different duplicated strings), answers "X; X" and "Y; Y": the pool names 4, although no answer names
more than 2.

## Strata

Every table has one row per group (known, notsure, recalled, unknown, and all) crossed with a citation band (all;
<=32: bins 0-2 to 17-32; 33-512: bins 33-64 to 257-512; >512: bins 513-1024 to 4097+), as the routes read maps the
bins. Every difference is paired over the papers of the row; its 95% interval is a percentile bootstrap that resamples
author blocks (`shared_core.stats.paired.bootstrap_ci`; resamples and level from core/config/base.yaml `evaluate`, the
seed is the answer runs').

## Metrics

`papers.csv`, one row per paper, pool and selector (no choice row for a pool the answer step asked no choice
question about):

| Column | Meaning |
|---|---|
| `paper_id`, `group`, `citation_bin`, `block_id` | the paper, its group in the split, its citation bin, its author block |
| `band` | its citation band: <=32, 33-512 or >512 |
| `arm`, `k` | the pool: starts (the method) or ordinary (the comparator), cut to its first k candidates |
| `selector` | what picks the returned answer: `count` (the answer most candidates wrote), `forward_sum` or `forward_mean` (the highest forward score), `choice` (the model's own choice; with one option only, the most written answer). Ties: the first written |
| `answer` | the returned answer's place among the pool's distinct answers; empty when the pool holds no answer with a name (then the empty answer is scored) |
| `ref_m`, `ref_m_strict`, `ref_h`, `ref_names`, `ref_recall`, `ref_jaccard` | the reference (the stored greedy answer): the six metrics below |
| `m` | true authors the returned answer names (M: identities matched at levels L1-L4) |
| `m_strict` | the same at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough) |
| `h` | made-up names (H: names written that match no true author) |
| `names` | names written |
| `recall` | M / (M + U), U = true authors not named: the share of the true authors named |
| `jaccard` | M / (M + U + H) = 1 - HR2 (docs/decisions.md 2026-11-18): fewer made-up names raise it with M fixed, so it is not recall |
| `d_m`, `d_m_strict`, `d_h`, `d_names`, `d_recall`, `d_jaccard` | returned minus reference |
| `recovered_ids`, `lost_ids` | true authors the returned answer names and the reference does not; the reverse |
| `recovered_names`, `lost_names` | those true authors, joined with "; " |
| `rescued`, `lost` | 1 when the reference names no true author and the returned answer names one; 1 for the reverse |

`pools.csv`, one row per paper and pool:

| Column | Meaning |
|---|---|
| `pool_true`, `pool_strict` | true authors named by any candidate of the pool (all levels; L1-L3) |
| `covered`, `covered_strict` | 1 when some candidate of the pool names a true author |
| `tokens` | tokens the pool took: every candidate's prompt and generated tokens plus the pool's shared pass (ordinary: the stored samples' tokens, a proxy, not compute of this run) |
| `distinct` | distinct answers in the pool |
| `donors` | donor papers drawn for the paper: up to `n_donors` other papers of the input with its field and citation bin and another author block (seeded) |
| `donor_true` | the mean, over the donors, of the donor's true authors the pool names (empty without a donor) |
| `donor_any` | the share of the donors with a true author the pool names (empty without a donor) |

`summary.csv`, one row per group, band, pool and selector:

| Column | Meaning |
|---|---|
| `papers` | papers in the row |
| `ref_m`, `ref_m_strict`, `ref_h`, `ref_names`, `ref_recall`, `ref_jaccard` | the reference's mean over the papers |
| `m`, `m_strict`, `h`, `names`, `recall`, `jaccard` | the returned answer's mean over the papers (recall and jaccard: the mean of per-paper values) |
| `d_m`, `d_m_strict`, `d_h`, `d_names`, `d_recall`, `d_jaccard` | the mean paired difference, returned minus reference |
| `d_m_low`, `d_m_high`, `d_m_strict_low`, `d_m_strict_high`, `d_h_low`, `d_h_high`, `d_names_low`, `d_names_high`, `d_recall_low`, `d_recall_high`, `d_jaccard_low`, `d_jaccard_high` | the ends of the 95% interval of that difference |
| `ref_m_total`, `m_total` | true authors named in total: by the reference, by the returned answers |
| `recovered_ids`, `lost_ids` | true authors recovered and lost, summed over the papers |
| `rescued`, `lost` | papers rescued (reference M 0, returned M above 0) and lost (the reverse) |

`direct.csv`, starts minus ordinary on the returned answer, one row per group, band, pool size and selector, paired on
the papers:

| Column | Meaning |
|---|---|
| `ordinary_m`, `ordinary_m_strict`, `ordinary_h`, `ordinary_names`, `ordinary_recall`, `ordinary_jaccard` | the ordinary pool's returned answer, mean over the papers |
| `starts_m`, `starts_m_strict`, `starts_h`, `starts_names`, `starts_recall`, `starts_jaccard` | the starts pool's returned answer, mean over the papers |
| `d_m` ... `d_jaccard`, each with `_low` and `_high` | the mean paired difference, starts minus ordinary, and its 95% interval (the column names of `summary.csv`) |

`coverage.csv`, one row per group, band and pool:

| Column | Meaning |
|---|---|
| `covered`, `covered_share`, `covered_strict` | questions with a true author somewhere in the pool; their share of the papers; the same at L1-L3 |
| `pool_true`, `pool_strict` | true identities in the pools, summed over the papers |
| `tokens`, `distinct` | tokens and distinct answers per question (means) |
| `ref_covered`, `ref_m_total` | questions whose stored greedy answer names a true author; the true authors it names in total |
| `d_covered`, `d_covered_low`, `d_covered_high` | starts rows only: the covered share minus the ordinary pool's of the same size, paired, with its 95% interval |

`donor_null.csv`, one row per group, band and pool:

| Column | Meaning |
|---|---|
| `papers_with_donors`, `donors` | papers with at least one donor; donors per paper (mean) |
| `donor_true`, `donor_any` | means over the papers with donors of the `pools.csv` columns: what the pool "reaches" of other papers' true authors |
| `own_true`, `covered_share` | the papers' own true authors the pool names (mean); the share of the papers whose pool names one |

## Refusals

An experiment file with a key missing or unknown; a shard without a run, without a complete run, or with two complete
runs; shard runs whose settings (the input's sha256 among them) differ; a shard that does not hold exactly its share of
the input's papers, or a paper without every pool at its size; an input file whose sha256 or part is not the answer
runs'; a paper of an unknown group or citation bin, or without a true author; a primary row the answer runs cannot give.
An incomplete run beside a shard's complete run is not read; `run.json` names it (`incomplete_runs_ignored`).

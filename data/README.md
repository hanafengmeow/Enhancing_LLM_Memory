# data/ -- results, inputs and caches

Everything here is written by code. What each stage reads and writes, file by file and column by
column, is in that stage's README (`src/elm/stages/<stage>/README.md`); what one run holds is in
that run's own generated `README.md`.

| Folder / file | Holds | Rule | Described in |
|---|---|---|---|
| `external/` | the old team's release files (copied from their repo) | read only, never edited | [prepare](../src/elm/stages/prepare/README.md) (`eval_sample_9108.csv.gz`), [metrics](../src/elm/authorship/metrics/README.md) (the two `*_scored.tsv.gz`) |
| `prepared/` | Step 0 output: the 9,108 papers and their MC questions | rebuilt only on purpose | [prepare](../src/elm/stages/prepare/README.md) |
| `splits/<name>/` | `split.csv` + `card.json` | frozen once a run used it; a new split gets a new name | [split](../src/elm/stages/split/README.md) |
| `runs/<stage>/<run_id>/` | one run: `run.json`, a generated `README.md`, the result files | written once, never edited; new settings -> new run | the stage's README |
| `runs/vectors/<method>/<run_id>/` | vector runs, grouped by method | same | [vectors](../src/elm/stages/vectors/README.md) |
| `cache/<stage>/` | resume caches (e.g. one file per OpenRouter request) | deletable; never a result | [filter](../src/elm/stages/filter/README.md) |
| `INDEX.md` | one row per run | rebuilt from every `run.json`, keeping the committed rows of other clones' runs not in git, by `src/elm/common/index.py` whenever a run card is written; never edited by hand, except to remove the row of an abandoned not-in-git run once its folder is deleted | |

Run ids: `<date>_<model>_<tag>` (e.g. `2026-10-05_qwen3-32b_full`); a comparison of runs:
`<date>_compare-<name>`. Elsewhere a run is named by its id under `runs/`
(`filter/2026-10-05_qwen3-32b_full`), never by a path.

# prepare (Step 0) -- the papers and their multiple-choice questions

## What it does

Takes **all 9,108 papers** of the old team's evaluation sample (13 citation bins, no sampling) and
builds, for every paper, the multiple-choice (MC) questions that the filter stage asks. Each MC
question shows four author lists (A-D); exactly one is the true list. The four constructions:

| MC mode             | File                          | Wrong options are…                                                | Built by |
|---------------------|-------------------------------|--------------------------------------------------------------------|----------|
| `random_field`      | `mc_random_field.jsonl`       | random authors of the same field; no name overlaps the truth (easy, version 1) | the old team's `DistractorBuilder` (authorship/distractors/random_field.py) |
| `same_field_swap`   | `mc_same_field_swap.jsonl`    | the true list with ONE name replaced by a field author (version 2) | the same (authorship/distractors/same_field_swap.py) |
| `no_title`          | `mc_no_title.jsonl`           | exactly the `random_field` items (same options, order and correct letter; nothing new is sampled); the filter's question for this mode hides the title (`config/prompts/mc_no_title.txt`). **Control**: a model that is still right is reading surface cues. | authorship/questions/mc4_no_title.py |
| `collaborator_swap` | `mc_collaborator_swap.jsonl`  | the true list with ONE name replaced by a **real co-author of the first author** (the first author itself is never replaced, unless the paper has a single author) | the old team's code + Semantic Scholar (authorship/distractors/collaborator_swap.py, collaborators.py) |

The field pools for the wrong options are built from all 9,108 papers (the same pools as in the
paper), and every random draw is seeded per paper and mode (`seed: 42`), so running the scripts
again gives the same files.

**Citation bins.** The old team put each paper in one of 13 bins by citation count: `0-2`, `3-4`,
`5-8`, `9-16`, `17-32`, `33-64`, `65-128`, `129-256`, `257-512`, `513-1024`, `1025-2048`,
`2049-4096`, `4097+`. Papers per bin: 796, 799, then 800 in each of the next eight bins, then 665,
326 and 122 in the top three.

**Fields (8).** medicine, psychology, biology, computer science, mathematics, physics, materials
science, chemistry.

## Reads

| Input | What |
|---|---|
| `data/external/eval_sample_9108.csv.gz` | The old team's evaluation sample, copied from their `data/release/eval_sample_9108.csv` (read only). **One row = one paper.** Columns below. |
| the old team's repo (`config/base.yaml -> paths.old_repo`) | Their distractor and collaborator code, imported read-only (never written to; `sys.dont_write_bytecode`). |
| Semantic Scholar API | The co-authors of every first author (only `fetch_collaborators.py`). |

Columns of `eval_sample_9108.csv.gz`:

| Column         | Meaning |
|----------------|---------|
| `paper_id`     | Semantic Scholar paper id (40 hex characters). Our key everywhere. |
| `record_id`    | The old team's own record id. |
| `title`        | Paper title. 7 titles contain stray newlines; `authorship.papers.load_eval_sample` cleans them. |
| `year`         | Publication year. |
| `field`        | One of the 8 fields above. |
| `citations`    | Citation count. |
| `citation_bin` | One of the 13 bins above. |
| `n_authors`    | Number of authors. |
| `authors`      | JSON list of author names, in order. **This is the ground truth.** |
| `doi`          | DOI of the paper. |
| `venue`        | Journal or conference name. |
| `doc_type`     | Document type (for example `Journal`). |

## Writes

Everything goes to `data/prepared/` (rebuilt only on purpose; every later stage reads it).

| File                          | Rows  | Status |
|-------------------------------|-------|--------|
| `papers_9108.csv`             | 9,108 | complete: every paper of the old team's evaluation sample |
| `mc_random_field.jsonl`       | 9,108 | complete |
| `mc_same_field_swap.jsonl`    | 9,108 | complete |
| `mc_no_title.jsonl`           | 9,108 | complete |
| `mc_collaborator_swap.jsonl`  | 286   | **partial sample**: only papers whose first author has been fetched from Semantic Scholar so far |
| `collaborators_cache/`        | 279 files | **partial**: one file per fetched first author (8,929 when complete) |
| `collaborators_fetch.log`     |       | progress log of the last fetch (git-ignored) |

- `papers_9108.csv`: **one row = one paper**, ordered by citation bin from `0-2` to `4097+`, and in
  the original file order inside each bin.
- `mc_<mode>.jsonl`: **one line = one question for one paper** (same papers and order as
  `papers_9108.csv`; `mc_collaborator_swap.jsonl` holds only the fetched papers, so it grows while
  the fetch runs -- build it again to add papers; the filter stage asks this mode only for the
  papers in the file).
- `collaborators_cache/`: **one small JSON file = one first author** (the file name is a hash of the
  name), made by the old team's `CollaboratorIndex`. Keys: `query` (the name searched), `author_id`
  (Semantic Scholar id of the top hit, `null` if none), `collaborators` (that author's co-authors,
  most frequent first, from their 20 listed papers). Keep this folder: Semantic Scholar changes
  over time, so the cache is what makes the questions reproducible.

Caveat of `collaborator_swap` (inherited from the old team's method): the first author is looked up
on Semantic Scholar **by name only** and the top hit is used. For a common name such as "S. Bree"
the co-authors can belong to a different person with the same name. The options are still real
people, but not always this author's own colleagues.

## Metrics

This stage asks no model, so it has no metrics of its own; these are the columns it writes.

| Column | File | Meaning |
|---|---|---|
| `paper_id` | all | Same id as in `eval_sample_9108.csv.gz`. |
| `title` | all | Title, with whitespace cleaned. |
| `year` | all | Publication year. |
| `field` | all | Field. |
| `citations` | all | Citation count. |
| `citation_bin` | all | Citation bin (one of the 13 bins). |
| `n_authors` | papers_9108.csv | Number of true authors. |
| `authors_json` | papers_9108.csv | JSON list of the true author names, in order. |
| `true_authors` | mc files | List of the true author names. |
| `mode` | mc files | `random_field`, `same_field_swap`, `no_title` or `collaborator_swap`. |
| `options` | mc files | List of 4 author lists, in the order A, B, C, D. |
| `correct_index` | mc files | Position of the true list in `options` (0-3). |
| `correct_label` | mc files | The same as a letter (A-D). |
| `fell_back` | mc_collaborator_swap.jsonl | `true` if the first author had fewer than 3 usable co-authors; the old team's code then builds the item like `same_field_swap`. |

## How to run

On the laptop (CPU). The MC questions need the old team's repo at `config/base.yaml -> paths.old_repo`.

```bash
.venv/bin/python scripts/prepare/build_questions.py              # papers + random_field, same_field_swap, no_title (about half a minute)
.venv/bin/python scripts/prepare/fetch_collaborators.py          # co-authors from Semantic Scholar (network, resumable)
.venv/bin/python scripts/prepare/build_collaborator_questions.py # mc_collaborator_swap.jsonl from the fetched co-authors
```

It is already done; running `build_questions.py` again gives the same files. To use a random
sample instead of every paper, set `prepare.per_bin` in `config/base.yaml` to a number.

The fetch needs 8,929 first authors x 2 API calls and is resumable: stop it any time and run it
again; every answer is cached, and an author whose calls failed (rate limit, network) is not
cached and is tried again. **It needs a free API key to finish in reasonable time.** Without a key
(tested 2026-10-05) the first ~45 authors took 3 seconds each, then Semantic Scholar slowed us to
about 18 seconds per author, about 44 hours for all of them; so far only a sample is fetched (200
papers spread over all bins: `--limit 200`). Ask for a key at
<https://www.semanticscholar.org/product/api#api-key-form>, put `S2_API_KEY=...` in `.env`, and run
the command again; with a key it should take a few hours (not measured). `build_collaborator_questions.py`
is fast, needs no network, and can be run on a partial fetch and again later.

## Known data caveats

Some true author lists in the old team's data are not clean. We **keep these papers** (nothing is
dropped), but their open-question score should be read with care. Counts over all 9,108 papers:

| Problem                                              | Papers | Effect |
|------------------------------------------------------|--------|--------|
| **Every** true author is a last name only (`Arndt`)  | 30     | A correct answer with initials or first names cannot match, so HR2 = 1. The paper always looks like "can't say". |
| At least one true author is a last name only         | 73     | (includes the 30 above) Those authors can never be matched. |
| A name appears twice in the true list                | 74     | The model must also say it twice to be perfect. |
| The true list does not even match itself             | 1      | `1d2357d9...`: two people stored as one name ("Sally E Smith and David J Read"). |

The 30 last-name-only papers are spread over the bins `0-2` to `513-1024` (between 1 and 6 per
bin). To list them, look for rows of `papers_9108.csv` where no name in `authors_json` contains a
space.

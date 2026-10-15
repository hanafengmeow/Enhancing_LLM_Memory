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

**The `team` kind (plan v3, section 1.4; `mc_team.jsonl`, built by `team_items.py` with
`authorship/distractors/real_team.py`, apart from the four modes above, which stay as the record of the
10/5 run).** The three wrong options are the author lists of three other papers of the dataset: same
field; same list size (number of authors, capped at 8) and the same side of the cap -- a true list of
more than 8 authors (shown as the first 8 and "et al.") gets false lists of more than 8 authors, a
shorter one gets lists of its exact size, so "et al." never marks an option (a hard constraint of the
pool; only when the pool has too few lists on that side, the other side fills in and `et_al_mismatch`
counts those lists); same citation bin, widened step by step to the neighbouring bins (one bin each
way, two, any bin) only until three qualify; no author in common (surname + first initial of the
names as the question shows them, `names.author_keys`: "Sanghyun (Hugh) Kim" is shown "S. Kim", so no
false list may show an "S. Kim"); among those, at every step the nearest bin first and then the
closest publication year (so even "any bin" goes outward bin by bin); reuse cap: at most 3 uses per
paper, soft -- filled from the least-used sources when the pool runs out even in any bin, recorded in
`over_cap`. The uses are counted with the papers built in a seeded random order
(`real_team.draw_order`), not in file order: the file is sorted by citation bin, and drawing in that
order let the low bins use up the sources first, so the top bins (`4097+`: 122 papers) took most of
their false lists from far-away low bins. The output keeps file order. All four
options are written "initial. surname" (`names.initial_surname`), so no option stands out by its
format. The item stores the options in the canonical order [true, false 1, false 2, false 3] and the
four Williams orders in which the filter asks the question (ABDC, BCAD, CDBA, DACB): the true list sits
once in each position and each option directly follows each other option once. The same rule with 19
lists and no reuse cap gives the fast-score candidates of plan v3 section 5 (`candidates.jsonl`): the
true list, the item's three false lists, sixteen more, and each of the first 8 true authors alone
(`author_first`; only the first 8 names are ever scored, `names.scored_names`). The 20 lists are
distinct as lists of names, not only by source paper: a team that several papers carry appears once,
the extras skip the question's four lists by name, and sources are drawn until 19 distinct false lists
exist or the pool is exhausted (`n_lists` says how many there are). Worked example: for a 2-author
chemistry paper of 2004 in bin `33-64`, the sources are 2-author chemistry papers of bin `33-64` whose
years are closest to 2004 and whose authors share no surname + initial with the true pair; if fewer
than three such papers are still under the cap, bins `17-32` and `65-128` are added, and so on.

**The second draw (kind `team_b`, `mc_team_b.jsonl`; plan v3 section 1.4 (iii)).** For a seeded
sample of papers stratified by citation bin (`prepare.second_draw` in base.yaml: `n_papers: 500`,
`seed: 42`; 500 / 13 bins = 38 or 39 per bin, in file order inside a bin, `random.Random(seed)`),
the same script draws three more false lists by the same rule from the same pool, never one of the
first draw's three sources nor one of its four lists by name, asked in the same four orders. The
reuse cap is part of the rule: the second draw continues the first draw's final reuse counter (every
use of the first draw counts) over the sample in a seeded random order, with tie-breaks seeded per
paper with the second draw's seed. A fresh counter of its own would let the 500 papers take the
nearest free teams, so their lists would be closer in bin than the first draw's and the agreement
between the draws would mix the draw with a change of difficulty. The
measure run asks both items; the label stage labels the paper by the first draw and reports how often
the pass label agrees between the draws (a model that prefers one team for reasons unrelated to the
truth passes both draws with probability about 1/16). Worked example: the chemistry paper above gets
three other 2-author chemistry papers of bin `33-64` that are still under the cap after the first
draw, the closest in year among those; its `first_draw_sources` are the first draw's three.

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
| Semantic Scholar API | The co-authors of every first author: `fetch_collaborators.py` (by name, with the old team's code, needs a key) and `fetch_coauthors.py` (by paper id, **without a key**; see below). |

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
| `mc_team.jsonl`               | 9,108 | complete (plan v3; `build_team_items.py`) |
| `candidates.jsonl`            | 9,108 | complete (the same script) |
| `mc_team_b.jsonl`             | 500   | complete (the same script): the second draw of the false lists for the sampled papers (`prepare.second_draw`) |
| `mc_coauthor.jsonl`           | 7,060 | complete (plan v3; `build_coauthor_items.py`): the papers that can have a coauthor item |
| `team_items_card.json`        | 1     | the build card of the four plan-v3 files above (see below), rewritten by each build |
| `collaborators_cache/`        | 279 files | **partial**: one file per fetched first author (8,929 when complete) |
| `collaborators_fetch.log`     |       | progress log of the last fetch (git-ignored) |
| `coauthors_cache/`            | 1 file per paper + 1 per first author | the keyless fetch (`fetch_coauthors.py`): `papers/<paper_id>.json` (the batch answer) and `authors/<author_id>.json` (the author's papers with their authors) |
| `coauthors.jsonl`             | grows with the fetch | one row per paper whose first author is fetched: the first author's id and name, the number of papers, the co-authors with shared-paper counts; rebuilt from `coauthors_cache/` at the end of every run |
| `coauthors_fetch.log`         |       | progress log of the keyless fetch, appended (git-ignored) |

- `papers_9108.csv`: **one row = one paper**, ordered by citation bin from `0-2` to `4097+`, and in
  the original file order inside each bin.
- `mc_<mode>.jsonl`: **one line = one question for one paper** (same papers and order as
  `papers_9108.csv`; `mc_collaborator_swap.jsonl` holds only the fetched papers, so it grows while
  the fetch runs -- build it again to add papers; the filter stage asks this mode only for the
  papers in the file).
- `mc_team.jsonl`: **one line = one `team` item for one paper** (same order as `papers_9108.csv`); a
  paper whose field and list size give fewer than 3 sources even in any bin has no line (the script
  prints how many). `candidates.jsonl`: **one line = the 20 candidate lists of one paper**;
  `lists[0]` is the true list and `lists[1:4]` are the item's three false lists, in the same order.
  Both are read with `results.load_mc_team()` and `results.load_candidates()`. `mc_team_b.jsonl`:
  **one line = the `team_b` item of one sampled paper** (bin order, file order inside a bin; a sampled
  paper left with fewer than 3 new sources has no line); read with `results.load_mc_team_b()`.
- `mc_coauthor.jsonl`: **one line = one `coauthor` item for one paper** (same order as
  `papers_9108.csv`). A co-author never stands in when it is an author of the paper by surname + first
  initial of the shown form (`names.author_keys`), written either way round: Semantic Scholar's
  "Qiang Xiao" is the stored "X. Qiang" (read as first word = surname, initial of the last word;
  `coauthor.reversed_key`), and "Sanghyun Kim" is the stored "Sanghyun (Hugh) Kim" (both shown "S. Kim").
- `team_items_card.json`: **how the plan-v3 files were built**, one section per builder, keyed by the
  kind (`team`: mc_team.jsonl, candidates.jsonl, mc_team_b.jsonl; `coauthor`: mc_coauthor.jsonl; a
  build rewrites its own section and keeps the other). Each section holds `built` (the date), `limit`
  (null = every paper), `settings` (team: `seed`, `bins`, `list_cap`, `reuse_cap`, `bin_windows`,
  `n_false`, `n_false_lists`, `second_draw`; coauthor: `seed`, `list_cap`, `n_false`), `inputs` (the
  sha256 of papers_9108.csv, and of coauthors.jsonl for the coauthor items), `outputs` (per file its
  `sha256` and `n_lines`), `git_commit` and `code_warning` (common/provenance.git_info: the last commit
  that changed code, and a note when code was changed but not committed). Read with
  `results.load_build_card()`; `--rebuild-check` refuses a card that does not record the kept files.

The rule values are settings, read from `config/base.yaml` (`prepare.list_cap: 8`, `prepare.team:
{reuse_cap: 3, bin_windows: [0, 1, 2, any]}`, `prepare.candidates.n_false_lists: 19`,
`prepare.second_draw: {n_papers: 500, seed: 42}`, `seed: 42`), each by the one module that owns it
(`names.LIST_CAP`, `real_team.REUSE_CAP` / `WINDOWS`, `team_items.N_CANDIDATES`); a misspelt key of the
`prepare` section is refused. The 3 false lists of a question stay in code (`real_team.N_FALSE`: the
question has four options).
- `collaborators_cache/`: **one small JSON file = one first author** (the file name is a hash of the
  name), made by the old team's `CollaboratorIndex`. Keys: `query` (the name searched), `author_id`
  (Semantic Scholar id of the top hit, `null` if none), `collaborators` (that author's co-authors,
  most frequent first, from their 20 listed papers). Keep this folder: Semantic Scholar changes
  over time, so the cache is what makes the questions reproducible.

Caveat of `collaborator_swap` (inherited from the old team's method): the first author is looked up
on Semantic Scholar **by name only** and the top hit is used. For a common name such as "S. Bree"
the co-authors can belong to a different person with the same name. The options are still real
people, but not always this author's own colleagues.

- `coauthors_cache/` and `coauthors.jsonl` (the keyless fetch, `authorship/distractors/coauthors_s2.py`)
  avoid that caveat: the paper is looked up **by its Semantic Scholar id** (`paper_id`), so the first
  author is the one Semantic Scholar lists on this very paper, and the co-authors are the union of the
  other authors over all of that author's papers. `papers/<paper_id>.json` holds `paper_id`, `paper`
  (the batch entry: `paperId`, `authors` with `authorId` and `name`; `null` when Semantic Scholar does
  not know the id) and `fetched_at`. `authors/<author_id>.json` holds `author_id`, `found` (`false` on a
  404), `n_papers`, `truncated` (`true` if paging stopped at 10,000 papers), `papers` (each with
  `paperId`, `title`, `year`, `authors`) and `fetched_at`. A paper whose call failed has no file and is
  asked again on the next run. Keep this folder: it is the only copy of the fetch (Semantic Scholar
  changes over time). Worked example: paper `e7f41e22...` (first in `papers_9108.csv`) gives first
  author "S. Bree" with her own Semantic Scholar id; her co-authors are everyone who shares a paper with
  that id, each with the number of papers shared.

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
| `options` | mc files | List of 4 author lists. `mc_<mode>.jsonl`: in the order A, B, C, D, names as stored. `mc_team.jsonl` and `mc_coauthor.jsonl`: in the canonical order true, false 1, false 2, false 3 (the shown orders are `orders`); every name "initial. surname"; every author of the source paper (the question shows the first 8 and "et al.", `names.format_list`). |
| `correct_index` | mc files | Position of the true list in `options` (0-3; always 0 in `mc_team.jsonl` and `mc_coauthor.jsonl`). |
| `correct_label` | mc files | The same as a letter (A-D). |
| `fell_back` | mc_collaborator_swap.jsonl | `true` if the first author had fewer than 3 usable co-authors; the old team's code then builds the item like `same_field_swap`. |
| `kind` | mc_team.jsonl, mc_team_b.jsonl, mc_coauthor.jsonl | `team`: the wrong options are real author lists of other papers; `team_b`: the second, independent draw of those lists for the sampled papers; `coauthor`: the true list with one author replaced by a real co-author of the first author. |
| `false_sources` | mc_team.jsonl, mc_team_b.jsonl | The `paper_id` of the three papers whose author lists are `options[1:4]`, in that order. |
| `first_draw_sources` | mc_team_b.jsonl | The `false_sources` of the same paper's `team` item: the second draw never uses these papers, nor their lists by name. |
| `orders` | mc_team.jsonl, mc_team_b.jsonl, mc_coauthor.jsonl | The four orders in which the filter asks the question, each a list of the canonical option indexes shown at A, B, C, D: `[0,1,3,2]`, `[1,2,0,3]`, `[2,3,1,0]`, `[3,0,2,1]` (ABDC, BCAD, CDBA, DACB). |
| `format` | mc_team.jsonl, mc_team_b.jsonl, mc_coauthor.jsonl, candidates.jsonl | `initial_surname`: every name is written "initial. surname" (`authorship/names.py`). |
| `bin_window` | mc_team.jsonl, mc_team_b.jsonl, candidates.jsonl | How far the citation bin was widened to find the lists (`mc_team.jsonl`, `mc_team_b.jsonl`: the question's three false lists; `candidates.jsonl`: the sixteen extra lists): 0 = the same bin, 1 = one bin each way, 2 = two bins each way, 3 = any bin; `null` when none was found. |
| `over_cap` | mc_team.jsonl, mc_team_b.jsonl | How many of the three false lists come from a paper already used 3 times (the reuse cap is soft: the least-used sources fill in only when no other source existed even in any bin; the second draw continues the first draw's counter, so a first-draw use counts). |
| `et_al_mismatch` | mc_team.jsonl, mc_team_b.jsonl, candidates.jsonl | How many of the false lists (the item's three; the candidate row's nineteen) are on the other side of the 8-name cap than the true list, so "et al." shows in some options and not in others; 0 unless the pool had too few lists on the true list's side even in any bin (the only case in which the other side fills in). |
| `lists` | candidates.jsonl | The candidate author lists, every name "initial. surname", distinct as lists of names: index 0 the true list, 1-3 the question's false lists, 4-19 sixteen more by the same rule without the reuse cap; fewer than 20 when the field and list size give fewer distinct lists. |
| `sources` | candidates.jsonl | The `paper_id` behind each entry of `lists` (index 0: the paper itself). |
| `author_first` | candidates.jsonl | Each of the first 8 true authors alone as a one-name list (`names.scored_names`: only the first 8 names of a list are scored), for the order-free first-name margin of plan v3 section 5. |
| `n_lists` | candidates.jsonl | Length of `lists` (20 when the pool gave 19 distinct false lists; fewer when it was exhausted). |
| `swap_position` | mc_coauthor.jsonl | The 1-based position replaced in all three wrong options: 2 to min(number of authors, 8), drawn per paper with a seeded generator; never the first author, always among the 8 names the question shows. |
| `swapped_out` | mc_coauthor.jsonl | The true author at that position ("initial. surname"). |
| `swapped_in` | mc_coauthor.jsonl | The three co-authors of the first author who replace it, one per wrong option (`options[1:4]`), "initial. surname": real colleagues who are not authors of this paper (compared by surname + first initial of the shown form, `names.author_keys`, the co-author's name read both ways round), written in Latin letters, drawn uniformly from those that can stand in. |
| `swapped_in_ids` | mc_coauthor.jsonl | Their Semantic Scholar author ids (from `coauthors.jsonl`). |
| `swapped_in_shared_papers` | mc_coauthor.jsonl | How many papers each of them shares with the first author (kept, so a harder subset with the closest colleagues can be analysed). |
| `n_stand_ins` | mc_coauthor.jsonl | How many co-authors could have been drawn for this paper. |
| `first_author_id` | coauthors.jsonl | Semantic Scholar id of the first author of this paper (the first entry of the paper's author list in Semantic Scholar); `null` when Semantic Scholar does not know the paper or lists no id for that author. |
| `first_author_name` | coauthors.jsonl | That author's name as Semantic Scholar writes it (may differ from `authors_json`, e.g. "S. Bree" vs "Sjoerd Bree"); `null` with `first_author_id`. |
| `n_author_papers` | coauthors.jsonl | Number of papers Semantic Scholar lists for the first author (at most 10,000); `null` with `first_author_id`. |
| `coauthors` | coauthors.jsonl | List of `{author_id, name, n_shared_papers}`: every other author over the first author's papers, counted once per paper, most shared papers first, then by name. Authors without a Semantic Scholar id are skipped. Empty when `first_author_id` is `null`. |
| `fetched_at` | coauthors.jsonl | UTC time (ISO) when the author's papers were fetched (when the paper was looked up, if it has no first author id). |

## How to run

On the laptop (CPU). The MC questions need the old team's repo at `config/base.yaml -> paths.old_repo`.

```bash
.venv/bin/python scripts/prepare/build_questions.py              # papers + random_field, same_field_swap, no_title (about half a minute)
.venv/bin/python scripts/prepare/fetch_collaborators.py          # co-authors from Semantic Scholar (network, resumable)
.venv/bin/python scripts/prepare/build_collaborator_questions.py # mc_collaborator_swap.jsonl from the fetched co-authors
.venv/bin/python scripts/prepare/fetch_coauthors.py              # co-authors WITHOUT a key (network, resumable): coauthors_cache/, coauthors.jsonl
.venv/bin/python scripts/prepare/build_team_items.py             # plan v3: mc_team.jsonl + candidates.jsonl + mc_team_b.jsonl (seconds; --limit N --out-dir DIR for a test)
gunzip -k data/prepared/coauthors.jsonl.gz                        # once: the co-author summary is in git only compressed
.venv/bin/python scripts/prepare/build_coauthor_items.py         # plan v3: mc_coauthor.jsonl (about two minutes; --limit N --out-dir DIR for a test)
.venv/bin/python scripts/prepare/build_team_items.py --rebuild-check      # the refactor check: nothing is written into data/prepared/
.venv/bin/python scripts/prepare/build_coauthor_items.py --rebuild-check
```

`build_team_items.py` needs no network and not the old team's repo; it reads `papers_9108.csv` and
prints how far the bins had to widen, how many items took a source over the reuse cap, how many could
not keep "et al." uniform (`et_al_mismatch`), how many papers have fewer than 20 candidates, and the
same for the second draw (its sample per bin). With `--limit N` the second draw samples from those N
papers (all of them when N is below `n_papers`). data/prepared/ is rebuilt only when the user decides.

`--rebuild-check` (both plan-v3 builders; the refactor check of `.claude/rules/done.md`) builds the files
into a temporary folder and prints, per file, whether it is byte-identical (sha256) to the file in
data/prepared/ (or `--out-dir`), which is not touched; a file that differs ends the script with exit
code 1. Run it before and after every change of the code that builds the items: a refactor must print
"byte-identical" for every file. `tests/stages/prepare/test_pipeline.py` runs the team check on every
test run (a few seconds) and checks 60 coauthor items against their lines of `mc_coauthor.jsonl` (the
coauthor items are drawn per paper, so a subset gives the same lines).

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

**The keyless fetch** (`fetch_coauthors.py`, 2026-10-14) needs no key at all: 19 batch calls give the
first author id of every paper (500 ids per call), then one call per distinct first author (one more
per 1,000 papers of a prolific author) gives that author's papers with their authors. It keeps at least
`--interval` seconds (default 1.0) between calls, waits 2, 4, 8, ... 64 seconds and asks again on a
429 or 5xx, and stops after `--max-fail-streak` (default 15) failed calls in a row; every answer is
cached, so stopping and running the same command again continues where it stopped. `--limit N` fetches
only the first N papers of `papers_9108.csv` (a test); `coauthors.jsonl` (`--summary`) is always rebuilt
from the whole cache (`--cache-dir`). Progress lines are appended to `coauthors_fetch.log` next to the
summary. The full run is NOT made on the laptop (user, 2026-10-14): it runs on another machine with only
Python, `pip install requests` and this repo (`PYTHONPATH=src`), and the cache folder and the summary are
copied back into `data/prepared/` afterwards; the exact commands are in the script's `--help`.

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

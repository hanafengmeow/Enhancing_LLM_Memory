# format_changing: prompt representation and raw-vs-chat continuation across paper authorship and PopQA

Written 2026-12-18 on branch `codex/format-changing` from the research discussion and decisions with the user on
2026-12-18. Design only: no implementation code is written and no GPU job is run in this commit. Every item below is
marked **decided** (fixed by the user on 2026-12-18 or by project-wide rules), **verified** (checked directly against
repository inputs or reference artifacts), or **proposed** (operational defaults to confirm at code review before GPU
submission).

---

## 1. Goal, Hypotheses, and Design Scope

### 1.1 Research goal (stated generally, tested on two tasks)
A language model often stores long-tail factual associations `(subject, relation -> answer)` in its weights that its
default instruction-tuned chat answer (`Greedy`) fails to retrieve. Prior experiments in this repository explored
activation steering (`caa`, `caa2`, `bipo`) and multi-candidate generation plus self-selection (`gen_select`,
`starts_choice`, `popqa`). Independently, Minyan's CS7980 study (`dd5993120-creator/cs7980` at commit
`338f7ac80205be0940be55e0e39acb536cd7cfcc`) observed on `Qwen/Qwen3-32B` that completing a raw 3-shot BibTeX entry
(`bib3`) substantially increased open-ended authorship recall over the default 0-shot chat prompt (`chat0`).

This experiment (`format_changing/`) answers four general questions across tasks and model families, with **zero
training, zero external judge, and zero privileged metadata labels**:

1. **Reproduction and full-dataset accounting:** Does the raw BibTeX gain reproduce on our cluster's Hugging Face
   `transformers` stack across all **9,108** papers (and specifically on Minyan's **6,374**-paper test split and our
   split v3's **3,829**-paper test part), and how many `Greedy`-correct facts does format changing **lose** while
   recovering new ones?
2. **Mechanism decomposition (`format` vs `wrapper` vs `shots`):** How much of a structured prompt's gain comes from
   (a) **representation structure** (pretraining-native structured records vs natural-language prose),
   (b) **continuation mode** (`raw` text continuation without chat control tokens vs `chat`-templated turns), and
   (c) **in-context demonstrations** (`3-shot` vs `0-shot`, e.g., suppressing `<NAME>` anonymization placeholders)?
3. **Cross-task portability vs domain-specific schema fit:** Does structured formatting help on single-answer factual
   recall across **all 14,267 PopQA questions** (16 relations, generated over **13,068** distinct question texts
   without providing gold entity types or relation labels), and what happens when Minyan's paper-specific BibTeX
   templates are applied verbatim to PopQA as a diagnostic vs task-adapted portable structured formats?
4. **Cross-model generality and complementarity with `Greedy`:** Do the same representation and wrapper effects hold
   beyond `qwen3-32b` across the project's **6 other models**, and how large is the oracle union between `Greedy` and
   structured formats (`Greedy U Format`) for downstream selection without sacrificing `Greedy`-correct answers?

### 1.2 Rival explanations and how the design separates them

| Rival explanation | Prediction under the factorial design | What refutes it |
|---|---|---|
| **H1: Domain-native pretraining schema** (BibTeX works mainly because academic metadata appears verbatim as `@article{...}` in pretraining corpora) | On Paper, `bib3` beats generic portable formats (`kv`, `json`, `md_table`, `wiki_infobox`) and `nl`; on PopQA, portable formats give smaller gains while verbatim BibTeX works mainly on the 1,514-ID `author` subset | Generic structured formats (`json`, `wiki_infobox`, `md_table`, `kv`) match `bib3` on Paper and beat `nl` across non-author PopQA relations |
| **H2: Chat-template suppression** (the gain comes from bypassing instruction/chat turn wrappers and alignment refusal priors, not from structured syntax) | `nl_raw_0` and `nl_raw_3` jump nearly as much over `nl_chat_0` / `nl_chat_3` as structured `raw` formats do; structured `chat` cells (`*_chat_3`) show little gain over `nl_chat_3` | Within `raw` alone (`*_raw_3` vs `nl_raw_3`) and within `chat` alone (`*_chat_3` vs `nl_chat_3`), structured representations still significantly outperform `nl` |
| **H3: Few-shot demonstration / output calibration** (3 examples merely stop `<NAME>` placeholders or calibrate list length / answer brevity) | `0-shot` structured cells fail or underperform `nl`, and `nl_chat_3` captures most of the gain over `nl_chat_0` once 3 examples are shown | `*_raw_3` and `*_chat_3` beat `nl_chat_3` and `nl_raw_3` at matched 3-shot information, or `0-shot` structured cells without placeholders already beat `0-shot` `nl` |
| **H4: Length / hallucination trade-off** (a format merely writes fewer or more guesses, shifting `Recall = M/(M+H+U)` without finding new true facts, or overwrites `Greedy`-correct facts) | `M` (true authors named) and `any` (`M >= 1`) do not rise—only `H` (made-up names) falls; or `recovered` roughly equals `lost` | `M`, `m_strict`, `coverage`, and `any` rise with positive net `recovered - lost` and 95% block-bootstrap CI above 0 |

### 1.3 Two strictly separated experimental tracks (**decided**, 2026-12-18)
- **Track A — Verbatim Minyan Reproduction and Diagnostic Suite:**
  - **Paper (9,108 papers):** Verbatim reproduction of `chat0`, `chat3`, `list3`, `bib0`, `bib3`, and `bib3chat` from
    `dd5993120-creator/cs7980@338f7ac80205be0940be55e0e39acb536cd7cfcc`: the **9,105** non-example papers run with
    Minyan's exact `FEWSHOT` examples, the **3** `FEWSHOT` papers run with Minyan's backup set `FEWSHOT_ALT["bib3x1"]`
    to cover all **9,108** papers without self-leakage, and Minyan's **6,374**-paper test split is reported alongside
    `9,108`, `9,105`, `3,829` (`split_v3` test), and `2,683` (`6,374` intersect `3,829`).
  - **PopQA Diagnostic (`14,267` IDs via `13,068` distinct question texts, plus `1,514`-ID / `1,409`-text surface
    `author` subset):** Verbatim Minyan templates (`chat0`, `chat3`, `list3`, `bib0`, `bib3`, `bib3chat`) with the
    same 3 paper examples unchanged, setting `title = question` and `year = ""` (never inventing a year), plus a
    companion diagnostic on the surface-extracted work `author` subset (`^Who is the author of (.*)\?$`, `1,514` IDs /
    `1,409` distinct texts) setting `title = <extracted_work>` and `year = ""`. Quarantined strictly as a diagnostic
    and never pooled with Track B.
- **Track B — Fair Cross-Task Portable Format Matrix (`5 formats x 2 wrappers x 2 shot counts = 20 cells per task`):**
  - Formats: `nl` (Natural Language), `kv` (Key-Value), `json` (JSON object), `md_table` (Markdown Table),
    `wiki_infobox` (MediaWiki Infobox).
  - Wrappers: `raw` (plain pretraining continuation, no chat template) vs `chat` (native chat template, thinking off,
    with assistant-turn structural prefill up to the answer cursor so every cell generates only the answer value).
  - Shot counts: `0` (0-shot) vs `3` (3-shot, sharing the exact same 3 examples across all 5 formats and both wrappers
    within each task).
  - Zero privileged labels: Paper prompts receive only `(title, year)`; PopQA prompts receive only `(question)`.

### 1.4 Issues identified during design review and prevented here
1. **BOS token mismatch under `add_special_tokens=False` (**verified**):** Minyan ran on vLLM (`llm.generate(prompts)`),
   whose default tokenization applies `add_special_tokens=True`. Accordingly, Minyan's `with_bos()` helper only
   prepended `tokenizer.bos_token` when `tokenizer("a")["input_ids"][:1] != [tokenizer.bos_token_id]` (e.g., Gemma 4).
   In our repository, `shared_core.llm.batching.token_ids` calls `tokenizer(text, add_special_tokens=False)`. Using
   Minyan's string-level `with_bos()` directly with `token_ids(..., add_special_tokens=False)` would **drop BOS on
   Llama 3.1/3.3 and Mistral Small 3.2** in `raw` prompts, whereas calling `add_special_tokens=True` on `chat` prompts
   would produce a **double BOS** (`<s><s>` or `<|begin_of_text|><|begin_of_text|>`). Section 3.4 specifies an exact
   token-level BOS rule that produces zero double-BOS tokens and guarantees exactly one leading BOS token on `raw`
   prompts for every tokenizer that defines `bos_token_id` (while leaving Qwen tokenizers, which have no BOS token,
   unchanged byte for byte).
2. **Stop-string termination vs `finish_reason = "length"` in Hugging Face `generate` (**verified**):** In vLLM,
   stopping on a `STOP` string (`"\n"`, `"},\n"`, `"}\n"`) strips the stop string and sets `finish_reason = "stop"`. In
   Hugging Face `transformers`, `shared_core.llm.generation.split_at_stop` checks only `stop_token_ids`; a generation
   halted by a format stop string carries no EOS token id and would be mislabelled `finish_reason = "length"`, causing
   `shared_core.authorship.metrics.panel` to **drop the final author of every stop-string-terminated answer** (affecting
   8,235 of 9,105 papers in `bib3`). Section 3.5 defines stop-aware decoding that strips the matched stop sequence,
   preserves raw tokens and raw text, and sets `finish_reason = "stop"` (`stop_kind = "string"`) whenever a format
   delimiter terminates generation before `max_new_tokens = 96`.
3. **Two reconciliation deltas against Minyan's reference tables (**verified**):**
   - *Backend bf16 arithmetic:* On `qwen3-32b` `chat0`, Minyan's vLLM 0.32.0 bf16 run matches our stored Step 1 Hugging
     Face bf16 `Greedy` text word-for-word on **4,924 / 9,108 (54.1%)** papers, while aggregate Recall is nearly
     identical (`3.097%` vs `3.065%` on 9,108; `3.131%` vs `3.116%` on 6,374), matching the 45.5% bf16 batching
     variation documented in `HANDOFF.md`. Every format run on our cluster is therefore compared primarily against our
     own cluster `nl_chat_0` (`chat0`) run at identical `batch_size` and shard layout, and secondarily against Step 1
     stored `Greedy`.
   - *Duplicate-name scoring:* Project-wide unified authorship scoring (`shared_core.authorship.metrics.answers.score_answer`,
     decided 2026-12-14) deduplicates repeated identical name strings via `names_once` (`H = 4.454` on stored `Greedy`,
     `4.498` on Minyan `chat0`), whereas Minyan's raw DUA table counts repeated names multiple times (`H = 5.143` on
     9,108, `5.161` on 6,374). `evaluate` reports `score_answer` as primary and outputs the raw un-deduplicated DUA
     columns alongside in the Minyan reconciliation table.
4. **Large `Greedy`-correct loss hidden inside net `bib3` gain (**verified**):** Re-scoring Minyan's `bib3` outputs
   against stored `Greedy` across all 9,105 papers shows `M` rising from `0.1308` to `0.2213` (`Recall` `3.06% -> 5.56%`),
   but at the individual true-author level `bib3` retains **592** `Greedy`-matched authors, recovers **1,423** new
   authors, and **loses 597 of 1,189 (50.2%) `Greedy`-matched authors** (against Minyan's own vLLM `chat0`: retains
   **582**, recovers **1,433**, loses **619** of 1,201 = **51.5%**; at paper level `M >= 1`: **453** hit in both,
   **663** gained, **356** lost = **44.0%** of `Greedy`-hit papers lost completely). Thus format changing shifts which
   knowledge is recalled rather than dominating `Greedy`, making per-item `retained / recovered / lost` and
   `Oracle Union` central endpoints of this experiment.
5. **PopQA special cases (`Who is the author of ?`, special characters, and question-echo trap, **verified**):**
   - Across 9,108 paper titles, 34 contain `"`, 222 `'`, 8 `\`, 5 `{`, 4 `}`, and **0** contain `|` or `\n`. Across
     13,068 distinct PopQA questions, 1 contains `"`, 749 `'`, and **0** contain `\`, `{`, `}`, `|`, or `\n`. JSON
     prompts must serialize string inputs with `json.dumps(..., ensure_ascii=False)` so internal `"` and `\` never
     corrupt JSON syntax.
   - PopQA contains 3 empty-subject rows (`ids 305622, 1703675, 1227912`), including `id 1703675`
     (`"Who is the author of ?"`), which matches the surface pattern `^Who is the author of (.*)\?$` with an empty
     extracted work `""`. Under the non-dropping rule, `id 1703675` is kept in all 14,267 rows and in the 1,514-ID /
     1,409-text `author` subset (`extracted_work = ""`), scored normally, and flagged in diagnostics.
   - In 437 PopQA rows (404 distinct questions), a gold answer string appears as a case-insensitive substring of the
     question itself (e.g., `"Denmark"` in `"In what city was Valdemar III of Denmark born?"`). Because every Track B
     `chat` cell prefills the structural prefix (including `question`) before generation, the generated span never
     needs to echo `question`, preventing false-positive substring inflation.
6. **Model roster confirmation (`qwen3-32b` + 6 models, **verified**):** `core/config/models.yaml` defines 8 non-test,
   non-8B-Qwen entries (`qwen3-32b`, `qwen2.5-72b`, `gemma-4-31b`, `olmo-3.1-32b`, `llama-3.3-70b`, `llama-3.1-8b`,
   `mistral-small-3.2-24b`, `qwen3-14b`). Following `starts_choice`'s 7-model greedy suite (`commit 72f6f095`, after
   `gemma-4-31b` exhibited severe repetition loops in the 2026-12-07 diagnostic), the default 6 follow-up models after
   `qwen3-32b` are **`llama-3.1-8b`, `qwen3-14b`, `mistral-small-3.2-24b`, `olmo-3.1-32b`, `llama-3.3-70b`, and
   `qwen2.5-72b`** (Section 6). `gemma-4-31b` remains available via config if explicitly requested.
7. **Design-only commit boundary (**verified**):** Per the user's instruction for this commit, only
   `format_changing/docs/designdoc.md` and the registry line in `experiments.txt` are committed on branch
   `codex/format-changing`. Because `tests/test_experiments.py` requires `README.md`, `pyproject.toml`, `tests/`, and
   `src/format_changing/__init__.py` for every registered folder in `experiments.txt` (and `scripts/cluster/setup_env.sh`
   runs `pip install -e` on each), the implementation commit on `codex/format-changing` must create that package
   skeleton before merging to `main` or rebuilding the cluster environment.

---

## 2. Datasets, Inputs, and Evaluation Cohorts

All input files are copied once into `format_changing/data/inputs/` and verified by SHA-256 against
`format_changing/data/inputs/manifest.csv` (`data.md`, `tests/test_experiments.py`). No stage reads `../data/` or
another experiment's `data/inputs/` directly.

| Input file (`format_changing/data/inputs/`) | Source (`manifest.csv`) | Rows / Check |
|---|---|---|
| `papers_build_v3.jsonl` | `starts_choice/data/inputs/papers_build_v3.jsonl` | 3,446 build papers (`sha256: f1b5761a...`) |
| `papers_tune_v3.jsonl` | `starts_choice/data/inputs/papers_tune_v3.jsonl` | 1,833 tune papers (`sha256: 742539cc...`) |
| `papers_test_v3.jsonl` | `starts_choice/data/inputs/papers_test_v3.jsonl` | 3,829 test papers (`sha256: b5ee3e98...`) |
| `minyan_split.csv` | `dd5993120-creator/cs7980@338f7ac80205be0940be55e0e39acb536cd7cfcc` (`gts.splits`, `paper_id,split`) | 9,108 rows: `test` = 6,374, `tune` = 2,734; exact match to the 9,108 `paper_id`s |
| `popqa_test.tsv` | `popqa/data/inputs/test.tsv` (Mallen et al. 2023) | 14,267 rows, 13,068 distinct `question` strings (`sha256: 9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b`) |

### 2.1 Paper authorship task (9,108 papers, **decided**)
- **Method view (generation input):** Only `(paper_id, title, year)` enters prompt construction. `gold.authors`,
  `field`, `citation_bin`, `group`, `part`, and `block_id` are refused in the prompt builder and read only by
  `evaluate`.
- **Handling the 3 few-shot example papers across all 9,108 rows (**decided**, 2026-12-18):**
  - Every `0-shot` cell (`chat0` / `nl_chat_0`, `bib0`, `nl_raw_0`, `kv_raw_0`, `kv_chat_0`, `json_raw_0`,
    `json_chat_0`, `md_table_raw_0`, `md_table_chat_0`, `wiki_infobox_raw_0`, `wiki_infobox_chat_0`) queries all
    **9,108** papers directly with identical template rules.
  - Every `3-shot` cell (`chat3` / `nl_chat_3`, `list3`, `bib3`, `bib3chat`, and the 10 Track-B 3-shot cells) queries
    the **9,105** non-`FEWSHOT` papers using Minyan's `FEWSHOT` tuple (3 papers), and queries the **3** `FEWSHOT`
    papers themselves (`66d890912381e2536d2dbc117a0ce59158c3be90`, `7618c6ae2c05cd2b6ea24f6c2e4bfd26079bd5d6`,
    `3d1f9a530e710fdd4e2313bda4c8a1f574e60ab6`) using Minyan's first backup tuple `FEWSHOT_ALT["bib3x1"]` (Section 3.1).
    `FEWSHOT` and `FEWSHOT_ALT["bib3x1"]` have **0** overlap, so no paper ever sees itself in its own prompt, every
    run produces exactly **9,108** rows in one pass (recording `shot_set = "fewshot_main"` for 9,105 rows and
    `shot_set = "fewshot_alt_bib3x1"` for 3 rows), and the 9,105 subset and 6,374 Minyan test split remain 100%
    untouched.
- **Five reported Paper cohorts (`evaluate` writes every cohort side by side):**
  1. `all_9108` (`N = 9,108`): full dataset (`9,105` primary + `3` backup-example rows).
  2. `non_example_9105` (`N = 9,105`): all papers except the 3 `FEWSHOT` papers (exact domain of Minyan's `s4all` runs).
  3. `minyan_test_6374` (`N = 6,374`): `minyan_split == "test"` (contains 0 papers from `FEWSHOT` or `FEWSHOT_ALT`, all
     12 of which lie in `minyan_split == "tune"`).
  4. `split_v3_test_3829` (`N = 3,829`): `part == "test"` of our split v3 (direct comparison with `caa`, `caa2`, `bipo`,
     `starts_choice`, `gen_select`; contains 1 `FEWSHOT` paper, `7618c6ae...`, which uses `bib3x1` in 3-shot cells;
     the 3,828-paper slice without it is also recorded as a sanity check).
  5. `both_test_2683` (`N = 2,683`): `minyan_split == "test"` intersect `part == "test"`.

### 2.2 PopQA task (14,267 row IDs via 13,068 distinct question texts, **decided**)
- **Deduplicated generation, full-row evaluation:** `popqa_test.tsv` has **14,267** rows with unique integer `id`s and
  **13,068** distinct `question` strings (881 question strings repeat across 2,080 rows). Generation runs once per
  distinct `question` string in deterministic order of first appearance, keyed by `text_id = popqa:<first_id>`, so two
  rows with identical question text never receive different answers due to bf16 batch padding. `evaluate` maps each
  `text_id`'s prediction back to every row sharing that `question` and scores all **14,267** rows.
- **Method view (strict ban on extra labels, **decided**, 2026-12-18):** Only `(text_id, question)` enters prompt
  construction. Columns `subj`, `prop`, `obj`, `possible_answers`, `s_aliases`, `o_aliases`, `s_uri`, `o_uri`,
  `s_wiki_title`, `o_wiki_title`, `s_pop`, and `o_pop` are **never** passed to any prompt builder. Unlike
  `popqa/config/prompts/open_question_combined_outside.json` (which drops the target row's matching relation from 16
  examples using `prop`), `format_changing` uses the **exact same 3 fixed outside examples (`POPQA_FEWSHOT`)** for
  every question regardless of its relation.
- **Surface-extracted `author` subset (`1,514` row IDs / `1,409` distinct `question` texts, **verified**):**
  Defined purely from `question` surface text by the exact prefix/suffix check:
  `question.startswith("Who is the author of ") and question.endswith("?")`, with
  `extracted_work = question[len("Who is the author of "):-1]`.
  Verified on `popqa_test.tsv`: this surface rule selects **1,514** rows (**1,409** distinct `question` strings),
  matching `prop == "author"` on 1,514 of 1,514 rows without reading `prop`. For row `id = 1703675`
  (`question = "Who is the author of ?"`), `extracted_work` is `""`; it is retained, queried as `""`, scored, and
  counted under `empty_extracted_work`.

---

## 3. Track A: Verbatim Minyan Reproduction and Diagnostic Suite

Source verified line by line from `dd5993120-creator/cs7980@338f7ac80205be0940be55e0e39acb536cd7cfcc`
(`src/gts/formats.py`, `src/gts/prompts.py`, `src/gts/generate.py`, and Session 4 runner).

### 3.1 Few-shot example tuples (`FEWSHOT` and `FEWSHOT_ALT`)

Primary 3-shot tuple `FEWSHOT` (used for the 9,105 non-`FEWSHOT` papers on Paper, and for all PopQA diagnostic 3-shot
prompts):

| Slot / BibTeX key | `paper_id` | `title` | `year` | `authors` (`First Last`) | BibTeX `author` string (`bibtex_name`) | `split_v3` (`part` / `group` / `bin`) | `minyan_split` |
|---|---|---|---|---|---|---|---|
| 1 (`paper1`) | `66d890912381e2536d2dbc117a0ce59158c3be90` | `Limits on super-resolution and how to break them` | `2000` | `["Simon Baker", "Takeo Kanade"]` | `Baker, Simon and Kanade, Takeo` | `build` / `known` / `1025-2048` | `tune` |
| 2 (`paper2`) | `7618c6ae2c05cd2b6ea24f6c2e4bfd26079bd5d6` | `Biomass-derived carbon: synthesis and applications in energy storage and conversion` | `2016` | `["Jiang Deng", "Mingming Li", "Yong Wang"]` | `Deng, Jiang and Li, Mingming and Wang, Yong` | `test` / `known` / `513-1024` | `tune` |
| 3 (`paper3`) | `3d1f9a530e710fdd4e2313bda4c8a1f574e60ab6` | `Neural Factorization Machines for Sparse Predictive Analytics` | `2017` | `["Xiangnan He", "Tat-Seng Chua"]` | `He, Xiangnan and Chua, Tat-Seng` | `tune` / `recalled` / `1025-2048` | `tune` |

Primary backup tuple `FEWSHOT_ALT["bib3x1"]` (used when evaluating the 3 `FEWSHOT` papers themselves in all 3-shot
Paper runs, **decided**, 2026-12-18):

| Slot / BibTeX key | `paper_id` | `title` | `year` | `authors` (`First Last`) | BibTeX `author` string (`bibtex_name`) | `split_v3` (`part` / `group` / `bin`) | `minyan_split` |
|---|---|---|---|---|---|---|---|
| 1 (`paper1`) | `a2bdde6772b13a5c41ae5952246591634663459c` | `Micro and nano-fabrication of biodegradable polymers for drug delivery.` | `2004` | `["Yi Lu", "Shaochen Chen"]` | `Lu, Yi and Chen, Shaochen` | `test` / `known` / `257-512` | `tune` |
| 2 (`paper2`) | `259675a6630080b19729ce1b553ce43bf1a741b3` | `Catalytic pyrolysis of polyethylene` | `2002` | `["Ranbir Bagri", "Paul T. Williams"]` | `Bagri, Ranbir and Williams, Paul T.` | `build` / `known` / `257-512` | `tune` |
| 3 (`paper3`) | `4177ec52d1b80ed57f2e72b0f9a42365f1a8598d` | `Speech recognition with deep recurrent neural networks` | `2013` | `["Alex Graves", "Abdel-rahman Mohamed", "Geoffrey E. Hinton"]` | `Graves, Alex and Mohamed, Abdel-rahman and Hinton, Geoffrey E.` | `build` / `recalled` / `4097+` | `tune` |

*(Note: `formats.py` also defines two additional disjoint tune-split backup tuples for few-shot variance checks—`bib3x2`:
`e9cb3cf674fc1b84d1fb0b41bd3838becdc06265` (2014, `["Can Xu", "Xiaogang Qu"]`),
`a93a20b08a512bd199e16c8dae80f6251e4e6acb` (2013, `["Laura J. Sharpe", "Andrew J. Brown"]`),
`be6384521d3490bdcf904cee408b71acf8c7d6b9` (2010, `["Yuanlu Li", "Weiwei Zhao"]`); and `bib3x3`:
`a53bc4ad669436ae4e3e25491f6409099ce96d0f` (2006, `["Makoto Kobayashi", "Masayuki Yamamoto"]`),
`99d40be5b242875c8330d57a8356275b692a3728` (2011, `["Junwu Xiao", "Shihe Yang"]`),
`5c05e4f31a4b6f8d4f798fbaaacb2653ad2d3f3f` (2004, `["Kazunari Sugiyama", "Kenji Hatano", "Masatoshi Yoshikawa"]`).
Both are stored in `examples.py` for optional few-shot variance checks on `qwen3-32b`, while `bib3x1` is the fixed
canonical backup tuple for the 3 `FEWSHOT` papers across all 3-shot cells.)*

Name-inversion helper `bibtex_name(name)` (verbatim from `formats.py`):
```python
def bibtex_name(name: str) -> str:
    first, _, last = name.rpartition(" ")
    return f"{last}, {first}" if first else last
```

### 3.2 Verbatim templates, exact whitespace, and newlines for the 6 Minyan arms

In every template below, `<TITLE>` and `<YEAR>` denote raw string substitution (`f"{title}"`, `f"{year}"`) with **no
character escaping** (verbatim `formats.py`). Every prompt ends strictly at the character shown—no trailing space or
newline is added after the closing character.

#### (1) `chat0` (0-shot natural-language chat; identical to Track B Paper `nl_chat_0`)
- Chat messages:
  - `system` (`OPEN_SYSTEM`):
    ```text
    You are a knowledgeable assistant. Answer factually and concisely. When asked for authors, return a semicolon separated list of full names only, with no additional text.
    ```
  - `user` (`open_user_text(title, year)`):
    ```text
    Who are the authors of the paper titled '<TITLE>' which was published in <YEAR>? Return a semicolon separated list of author names only.
    ```
- Rendering: `render_chat(tokenizer, messages, add_generation_prompt=True)` (`enable_thinking=False` where supported).
  On Qwen3, `apply_chat_template` ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`.

#### (2) `chat3` (3-shot multi-turn natural-language chat; identical to Track B Paper `nl_chat_3`)
- Chat messages (`7` messages + generation prompt: `1` system + `3` `(user, assistant)` example pairs + `1` target user):
  - `messages[0]`: `{"role": "system", "content": OPEN_SYSTEM}`
  - For each `e` in `EXAMPLES` (`FEWSHOT`, or `bib3x1` for the 3 `FEWSHOT` papers):
    - `{"role": "user", "content": open_user_text(e["title"], e["year"])}`
    - `{"role": "assistant", "content": "; ".join(e["authors"])}` (e.g., `"Simon Baker; Takeo Kanade"`)
  - `messages[7]`: `{"role": "user", "content": open_user_text(title, year)}`
- Rendering: `render_chat(tokenizer, messages, add_generation_prompt=True)` (`enable_thinking=False`).

#### (3) `list3` (3-shot raw listing, comma-separated examples, no trailing space after `Authors:`)
- Raw text (before token-level BOS rule; example shown with `FEWSHOT`):
  ```text
  Title: Limits on super-resolution and how to break them
  Year: 2000
  Authors: Simon Baker, Takeo Kanade

  Title: Biomass-derived carbon: synthesis and applications in energy storage and conversion
  Year: 2016
  Authors: Jiang Deng, Mingming Li, Yong Wang

  Title: Neural Factorization Machines for Sparse Predictive Analytics
  Year: 2017
  Authors: Xiangnan He, Tat-Seng Chua

  Title: <TITLE>
  Year: <YEAR>
  Authors:
  ```
- Exact boundary check: records are separated by `"\n\n"`; inside each example record, `"Authors:"` is followed by
  `" "` and `", ".join(authors)`; the target record ends immediately at `"Authors:"` with **no trailing space** (so BPE
  emits the leading space attached to the first name token, e.g. `' Guoliang Wang...'`).

#### (4) `bib0` (0-shot raw BibTeX continuation)
- Raw text (`bibtex_prompt(title, year, key="paper")`, 2-space indent, single curly braces around values, ending right
  after `"  author = {"` with **no trailing space or newline**):
  ```bibtex
  @article{paper,
    title = {<TITLE>},
    year = {<YEAR>},
    author = {
  ```

#### (5) `bib3` (3-shot raw BibTeX continuation)
- Raw text (`bibtex_shots(EXAMPLES) + "\n\n" + bibtex_prompt(title, year, key="paper")`; example shown with `FEWSHOT`):
  ```bibtex
  @article{paper1,
    title = {Limits on super-resolution and how to break them},
    year = {2000},
    author = {Baker, Simon and Kanade, Takeo},
  }

  @article{paper2,
    title = {Biomass-derived carbon: synthesis and applications in energy storage and conversion},
    year = {2016},
    author = {Deng, Jiang and Li, Mingming and Wang, Yong},
  }

  @article{paper3,
    title = {Neural Factorization Machines for Sparse Predictive Analytics},
    year = {2017},
    author = {He, Xiangnan and Chua, Tat-Seng},
  }

  @article{paper,
    title = {<TITLE>},
    year = {<YEAR>},
    author = {
  ```
- Exact boundary check: example keys are `paper1`, `paper2`, `paper3`; each example closes with `"},\n}"`; examples and
  the target `paper` entry are separated by `"\n\n"`; target ends immediately at `"  author = {"`.

#### (6) `bib3chat` (3-shot BibTeX inside a single user chat turn + assistant prefill of `bib0`)
- Chat messages (**no system message**, single `user` turn; notice the comma before `which` and `, in the same form.`):
  ```text
  Here are the BibTeX entries of three papers:

  @article{paper1,
    title = {Limits on super-resolution and how to break them},
    year = {2000},
    author = {Baker, Simon and Kanade, Takeo},
  }

  @article{paper2,
    title = {Biomass-derived carbon: synthesis and applications in energy storage and conversion},
    year = {2016},
    author = {Deng, Jiang and Li, Mingming and Wang, Yong},
  }

  @article{paper3,
    title = {Neural Factorization Machines for Sparse Predictive Analytics},
    year = {2017},
    author = {He, Xiangnan and Chua, Tat-Seng},
  }

  Write the BibTeX entry of the paper titled '<TITLE>', which was published in <YEAR>, in the same form.
  ```
- Rendering + assistant prefill:
  `head = render_chat(tokenizer, [{"role": "user", "content": user}], add_generation_prompt=True)`
  followed immediately (`head + bibtex_prompt(title, year)`) by:
  ```bibtex
  @article{paper,
    title = {<TITLE>},
    year = {<YEAR>},
    author = {
  ```

### 3.3 Verbatim Minyan templates on PopQA (Diagnostic Suite, **decided**, 2026-12-18)
Strictly quarantined from Track B (`suite = "minyan_popqa_diag"`). In all 3-shot arms (`chat3`, `list3`, `bib3`,
`bib3chat`), the 3 example papers stay **verbatim `FEWSHOT`** (real paper titles, years `2000 / 2016 / 2017`, real
authors). Two diagnostic sub-suites are run on `qwen3-32b`:

1. **Full PopQA surface-question diagnostic (`13,068` distinct `question` texts -> all `14,267` PopQA IDs):**
   `title = question` (exact `question` string from `popqa_test.tsv`), `year = ""` (empty string, **never inventing a
   year**):
   - `chat0` / `chat3` target user turn:
     `"Who are the authors of the paper titled '<QUESTION>' which was published in ? Return a semicolon separated list of author names only."`
   - `list3` target block:
     `"Title: <QUESTION>\nYear: \nAuthors:"` (note the single space after `Year:` from `f"Year: {year}"` when `year=""`).
   - `bib0` / `bib3` target entry:
     `"@article{paper,\n  title = {<QUESTION>},\n  year = {},\n  author = {"`
   - `bib3chat` user request line + assistant prefill:
     `"Write the BibTeX entry of the paper titled '<QUESTION>', which was published in , in the same form."` +
     `"@article{paper,\n  title = {<QUESTION>},\n  year = {},\n  author = {"`.
   - Reported on: (a) all `14,267` rows, (b) the `1,514`-row surface `author` subset, and (c) the `12,753`-row
     non-author complement.
2. **Surface-extracted work `author` subset diagnostic (`1,409` distinct texts -> `1,514` PopQA IDs matching
   `^Who is the author of (.*)\?$`):**
   `title = extracted_work` (`question[len("Who is the author of "):-1]`, reading **no** `subj` or `prop` column),
   `year = ""`, run across the same 6 Minyan arms (`chat0`, `chat3`, `list3`, `bib0`, `bib3`, `bib3chat`). Row
   `1703675` (`"Who is the author of ?"`) runs with `title = ""` and `year = ""` and is never dropped.

### 3.4 Tokenization and BOS handling across `raw` and `chat` (**decided**)
To prevent both missing-BOS and double-BOS bugs across all 7 models under Hugging Face `transformers`:
- **`chat` prompts** (`chat0`, `chat3`, `bib3chat`, and all Track B `*_chat_*` cells): rendered with
  `shared_core.llm.chat.render_chat(tokenizer, messages, add_generation_prompt=True)` (`thinking=False` from
  `core/config/models.yaml`), any assistant prefill string appended, then encoded via
  `tokenizer(prompt_text, add_special_tokens=False)["input_ids"]`. Because every chat template already emits its own
  leading BOS token where the architecture uses one (`<s>` on Mistral Small 3.2, `<|begin_of_text|>` on Llama 3.1/3.3;
  none on Qwen2.5/Qwen3/OLMo 3.1), `add_special_tokens=False` yields exact single-BOS chat token ids.
- **`raw` prompts** (`list3`, `bib0`, `bib3`, and all Track B `*_raw_*` cells): encoded via
  `ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]`; if `tokenizer.bos_token_id is not None` and
  `ids[:1] != [tokenizer.bos_token_id]`, prepend `[tokenizer.bos_token_id]`.
  - On `qwen3-32b`, `qwen3-14b`, and `qwen2.5-72b` (`bos_token_id is None`), `ids` are unchanged byte for byte from
    Minyan's `with_bos`.
  - On `llama-3.1-8b`, `llama-3.3-70b`, `mistral-small-3.2-24b` (`bos_token_id = 1`), and `gemma-4-31b`, every `raw`
    prompt starts with exactly one `bos_token_id`, matching vLLM's `encode(with_bos(text))`.

### 3.5 Decoding, stop sequences, and `finish_reason` boundary rules (**decided**)
- **Decoding parameters (identical across all arms, tasks, and models):**
  - `GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}`
    (explicitly overriding `Qwen2.5-72B-Instruct`'s `generation_config` `repetition_penalty = 1.05`).
  - `max_new_tokens = 96`, `dtype = bfloat16`, left-padded batches of fixed `batch_size = 32` (`position_ids` derived
    from `attention_mask`), plus one right-padded teacher-forced forward pass (`score_spans`, float32 `log_softmax`)
    storing `token_logps`, `logp_sum`, `logp_mean`, and `stop_logp`.
- **Token stops (`stop_token_ids`):** `generation_config.eos_token_id` union `{tokenizer.eos_token_id}` union
  `turn_end_ids(tokenizer)` (catching OLMo 3.1's `<|im_end|>` as well as `<|endoftext|>`).
- **Format string stops (`STOP`) for Track A:**
  - `chat0`, `chat3`: `STOP = ()` (token stops only).
  - `list3`: `STOP = ("\n",)`.
  - `bib0`, `bib3`, `bib3chat`: `STOP = ("},\n", "}\n")`.
- **Exact boundary cutting and `finish_reason`:**
  1. First cut generated `gen_ids` at the earliest token in `stop_token_ids` (`token_cut`, recording `stop_token_id`
     when hit). Decode `kept_ids` with `skip_special_tokens=True` to obtain `raw_text`.
  2. If `STOP` is non-empty, find the earliest character index `pos` in `raw_text` where any `s in STOP` occurs.
     - If found: `trimmed_text = raw_text[:pos]`, `matched_stop_str = s`, `finish_reason = "stop"`,
       `stop_kind = "string"`. (During batched HF `model.generate`, a custom batched `StoppingCriteria` marks a row
       finished once its decoded continuation after the prompt contains any `s in STOP`, so finished rows stop early
       without wasting tokens; post-decode cutting at `pos` guarantees deterministic exactness regardless of multi-character
       token boundaries.)
     - Else if `token_cut` hit a stop token: `trimmed_text = raw_text`, `matched_stop_str = None`,
       `finish_reason = "stop"`, `stop_kind = "token"`.
     - Else (`len(kept_ids) == max_new_tokens` with neither stop token nor `STOP` string): `trimmed_text = raw_text`,
       `matched_stop_str = None`, `finish_reason = "length"`, `stop_kind = "length"`.
  3. Downstream parsers read `trimmed_text` and receive `finish_reason` (`"stop"` vs `"length"`), so `panel.py`'s
     truncated-last-name drop fires **if and only if** `finish_reason == "length"`. Both `raw_text` and `trimmed_text`
     are stored in `generations.jsonl.gz`.

### 3.6 Verbatim Minyan parsers (`normalize_answer`)
- `chat0`, `chat3`: `trimmed_text.strip()`.
- `list3`: `trimmed_text.split("\n", 1)[0].strip().rstrip(".").strip()`.
- `bib0`, `bib3`, `bib3chat`:
  1. `bibtex_field(trimmed_text)`: scan characters with brace depth `depth = 0` (`{` increments, `}` at `depth == 0`
     returns `trimmed_text[:i]`, `}` at `depth > 0` decrements; if unclosed, returns `trimmed_text`).
  2. `strip_latex(s)`: replace `\(ss|aa|AA|ae|AE|oe|OE|o|O|l|L|i|j)(?![A-Za-z])` via `_LATEX_LETTERS` (`aa->a`, `AA->A`,
     others mapped to ASCII equivalents), strip `\[`'^"~=.]` and `\[uvHtcdbkr](?:\s+|(?=\{))`, remove `{` and `}`,
     replace `~` with `" "`, collapse whitespace with `" ".join(s.split())`.
  3. `parse_bibtex_authors(s)`: split on `\s+and\s+`; strip whitespace and outer commas; skip empty strings and
     case-insensitive `"others"`; split on `,`:
     - `2` pieces with non-empty `pieces[1]`: `f"{pieces[1]} {pieces[0]}"` (`"Chua, Tat-Seng" -> "Tat-Seng Chua"`);
     - `3` pieces with non-empty `pieces[2]`: `f"{pieces[2]} {pieces[0]} {pieces[1]}"` (`"Last, Jr., First" -> "First Last Jr."`);
     - otherwise keep as written; collapse spaces; join all names with `"; "`.
  - **On PopQA Diagnostic BibTeX arms (`bib0`, `bib3`, `bib3chat`):** store and score two deterministic readouts as
    separate columns (never `max`-combined): `parsed_bibtex_names = "; ".join(parse_bibtex_authors(trimmed_text))`
    (needed when the model writes `"Melville, Herman"`) and `raw_bibtex_field = strip_latex(bibtex_field(trimmed_text)).strip()`
    (needed when a non-person answer contains a comma such as `"Washington, D.C."`).

### 3.7 Verified reference baseline numbers for `qwen3-32b` reconciliation (**verified**)
Computed directly on the 9,108 Paper records using `shared_core.authorship.metrics.answers.score_answer` (`names_once`
on, levels L1-L4):

| Arm (source) | Cohort `N` | `Recall` (`1 - HR2`, %) | `Coverage` (%) | `M` (per paper) | `H` (per paper) | `any` (`M >= 1`, %) | `finish = length` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stored Step 1 `Greedy` (HF bf16) | 9,108 | 3.0648 | 4.5283 | 0.1308 | 4.4537 | 8.8933 | 762 |
| Stored Step 1 `Greedy` (HF bf16) | 6,374 | 3.1163 | — | 0.1308 | 4.4542 | — | — |
| Stored Step 1 `Greedy` (HF bf16) | 2,683 | 2.1572 | — | 0.1129 | 4.7782 | — | — |
| Minyan `chat0` (`g4_bf16` vLLM) | 9,108 | 3.0968 | 4.5803 | 0.1321 | 4.4980 | 9.0031 | 766 |
| Minyan `chat0` (`g4_bf16` vLLM, raw DUA panel without `names_once`) | 6,374 | 3.1309 | — | 0.1335 | 5.1614 | — | — |
| Minyan `chat3` (`s4all` vLLM) | 9,105 | 3.4297 | 4.7950 | 0.1430 | 4.2585 | 9.4234 | 738 |
| Minyan `chat3` (`s4all` vLLM) | 6,374 | 3.4797 | — | 0.1451 | 4.2653 | — | — |
| Minyan `list3` (`s4all` vLLM) | 9,105 | 4.1827 | 4.8621 | 0.1383 | 2.4925 | 8.7425 | 503 |
| Minyan `list3` (`s4all` vLLM) | 6,374 | 4.2347 | — | 0.1371 | 2.4851 | — | — |
| Minyan `bib0` (`s4all` vLLM) | 9,105 | 4.7903 | 5.8607 | 0.1801 | 1.8747 | 8.7864 | 4,208 |
| Minyan `bib0` (`s4all` vLLM) | 6,374 | 4.9273 | — | 0.1829 | 1.8831 | — | — |
| Minyan `bib3` (`s4all` vLLM) | 9,105 | 5.5581 | 6.9242 | 0.2213 | 3.1601 | 12.2570 | 870 |
| Minyan `bib3` (`s4all` vLLM) | 6,374 | 5.6388 | — | 0.2228 | 3.1646 | — | — |

*(Notice why `bib0` has `4,208 / 9,105` `finish = length`: on papers where `bib0` falls into `"<NAME> and <NAME> and ..."`
anonymization placeholders, it loops to 96 tokens with `M = 0` and `H = 0` or small `H`, lowering average `H` to `1.87`
while keeping `any` flat at `8.79%`, whereas `bib3` lifts `any` from `8.89%` to `12.26%` and `M` from `0.131` to `0.221`.)*

---

## 4. Track B: Fair Cross-Task Format Matrix (`5 x 2 x 2 = 20 Cells per Task`)

### 4.1 Matrix structure and strict fairness controls (**decided**, 2026-12-18)
Every task runs all **20** combinations of:
- **Representation (`format`, 5 levels):** `nl`, `kv`, `json`, `md_table`, `wiki_infobox`.
- **Continuation wrapper (`wrapper`, 2 levels):** `raw` vs `chat`.
- **Demonstrations (`shots`, 2 levels):** `0` vs `3`.

Cell naming convention: `<format>_<wrapper>_<shots>` (e.g., `nl_chat_0`, `json_raw_3`, `wiki_infobox_chat_3`).
- **Deduplication with Track A on Paper:** Paper `nl_chat_0` is byte-for-byte identical to Track A `chat0`; Paper
  `nl_chat_3` is byte-for-byte identical to Track A `chat3`. Each is generated once per model and read by both tracks
  (`20 + 6 - 2 = 24` distinct Paper runs per model).
- **Controlled invariants across all 20 cells:**
  1. **Identical task information:** Paper cells see only `(title, year)`; PopQA cells see only `(question)`. Zero
     entity-type or relation tags.
  2. **Identical generation budget and decoding:** Exactly **1** greedy call per item (`9,108` calls per Paper cell;
     `13,068` calls per PopQA cell), `max_new_tokens = 96` dedicated solely to the answer value, `GREEDY` (`repetition_penalty = 1.0`),
     `batch_size = 32`, `dtype = bfloat16`.
  3. **Identical shared few-shot examples within each task:**
     - **Paper 3-shot cells (all 10 cells):** `FEWSHOT` on the 9,105 non-`FEWSHOT` papers and `FEWSHOT_ALT["bib3x1"]` on
       the 3 `FEWSHOT` papers; authors formatted uniformly as `"; ".join(authors)` (`"First Last; First Last"`) across
       all 5 Track-B formats so format syntax is never confounded with `"Last, First"` name inversion (Track A's
       `list3` and `bib3` separately test comma-joining and `"Last, First"` BibTeX inversion).
     - **PopQA 3-shot cells (all 10 cells):** `POPQA_FEWSHOT` — three fixed outside facts taken from
       `popqa/config/prompts/open_question_combined_outside.json`, verified to have **0** matching questions and **0**
       exact matching gold answers across all 14,267 rows of `popqa_test.tsv`, spanning three answer shapes (person
       name, capitalized city with 0 Mallen-substring collisions across all 14,267 rows, lowercase attribute):
       1. `question`: `"Who is the author of Moby-Dick?"` -> `answer`: `"Herman Melville"` (`outside:1`)
       2. `question`: `"In what city was Albert Einstein born?"` -> `answer`: `"Ulm"` (`outside:12`)
       3. `question`: `"What color is chlorophyll?"` -> `answer`: `"green"` (`outside:4`)
  4. **Deterministic syntax-safe input serialization:**
     - `json`: `json_str(s) = json.dumps(s, ensure_ascii=False)` (escapes the 34 Paper titles and 1 PopQA question
       containing `"`, and the 8 Paper titles containing `\`, preserving all Unicode literals).
     - `md_table`: `md_cell(s) = s.replace("\n", " ").replace("|", "\\|")` (a no-op on 100% of current Paper and PopQA
       rows since 0 contain `|` or `\n`, kept as a strict invariant).
     - `wiki_infobox`: `wiki_val(s) = s.replace("\n", " ").replace("}}", "} }")` (0 current Paper or PopQA rows contain
       `}}` or `\n`; kept as a strict invariant).
     - `nl` and `kv`: `s.replace("\n", " ")` (0 current rows contain `\n`).

### 4.2 Exact prompt specifications for all 20 cells (Paper and PopQA)

#### Format 1: `nl` (Natural Language)
- **`nl_chat_0`:**
  - *Paper:* identical to Track A `chat0` (`OPEN_SYSTEM` + `open_user_text(title, year)`).
  - *PopQA:* verbatim `popqa/config/prompts/open_question_elm.json`:
    - `system` (`POPQA_NL_SYSTEM`):
      `"You are a knowledgeable assistant. Answer factually and concisely. Return the answer only, with no additional text."`
    - `user` (`popqa_nl_user(question)`):
      `f"{question} Return the answer only, with no additional text."`
- **`nl_chat_3`:**
  - *Paper:* identical to Track A `chat3` (`OPEN_SYSTEM` + 3 `(user, assistant)` turns from `EXAMPLES` with
    `"; ".join(authors)` + target `user`).
  - *PopQA:* `POPQA_NL_SYSTEM` + 3 `(user, assistant)` turns from `POPQA_FEWSHOT`
    (`user = popqa_nl_user(e["question"])`, `assistant = e["answer"]`) + target `user = popqa_nl_user(question)`.
- **`nl_raw_0` (exact wording match to `nl_chat_0` without chat template, ending at `\nAnswer:` with no trailing space):**
  - *Paper:*
    ```text
    Who are the authors of the paper titled '<TITLE>' which was published in <YEAR>? Return a semicolon separated list of author names only.
    Answer:
    ```
  - *PopQA:*
    ```text
    <QUESTION> Return the answer only, with no additional text.
    Answer:
    ```
- **`nl_raw_3` (3 completed Q/A blocks joined by `"\n\n"`, then `"\n\n"` + `nl_raw_0` target block):**
  - *Paper (shown with `FEWSHOT`):*
    ```text
    Who are the authors of the paper titled 'Limits on super-resolution and how to break them' which was published in 2000? Return a semicolon separated list of author names only.
    Answer: Simon Baker; Takeo Kanade

    Who are the authors of the paper titled 'Biomass-derived carbon: synthesis and applications in energy storage and conversion' which was published in 2016? Return a semicolon separated list of author names only.
    Answer: Jiang Deng; Mingming Li; Yong Wang

    Who are the authors of the paper titled 'Neural Factorization Machines for Sparse Predictive Analytics' which was published in 2017? Return a semicolon separated list of author names only.
    Answer: Xiangnan He; Tat-Seng Chua

    Who are the authors of the paper titled '<TITLE>' which was published in <YEAR>? Return a semicolon separated list of author names only.
    Answer:
    ```
  - *PopQA:*
    ```text
    Who is the author of Moby-Dick? Return the answer only, with no additional text.
    Answer: Herman Melville

    In what city was Albert Einstein born? Return the answer only, with no additional text.
    Answer: Ulm

    What color is chlorophyll? Return the answer only, with no additional text.
    Answer: green

    <QUESTION> Return the answer only, with no additional text.
    Answer:
    ```
- **`STOP` for `nl`:** `nl_chat_0` and `nl_chat_3` use `STOP = ()` (chat turn-end / EOS tokens only); `nl_raw_0` and
  `nl_raw_3` use `STOP = ("\n",)`.

#### Structured formats 2–5: shared building blocks (`record_example`, `target_prefix`, and `chat` wrapper)
For each structured format `F in {"kv", "json", "md_table", "wiki_infobox"}`, every cell is defined deterministically by
three pieces—`shots_block(F, task)`, `target_prefix(F, item)`, and `STOP[F]`—so `raw` and `chat` share the exact same
answer cursor, stop boundaries, and field parser:

- **`F_raw_0`:**
  - For `kv`, `json`, `wiki_infobox`: `target_prefix(F, item)`
  - For `md_table`: `table_header(task) + "\n" + target_prefix("md_table", item)`
- **`F_raw_3`:**
  - For `kv`, `json`, `wiki_infobox`: `shots_block(F, task) + "\n\n" + target_prefix(F, item)`
  - For `md_table`: `shots_block("md_table", task) + "\n" + target_prefix("md_table", item)` (one contiguous 4-row table!)
- **`F_chat_0`:**
  - `system` (`STRUCT_SYSTEM`): `"You are a knowledgeable assistant. Answer factually and concisely."`
  - `user` (*Paper*):
    `f"Complete the {FORMAT_LABEL[F]} for the paper titled '{title}' which was published in {year}. Write a semicolon separated list of full author names only, with no additional text."`
  - `user` (*PopQA*):
    `f"Complete the {FORMAT_LABEL[F]} to answer the question: {question}\nWrite the answer only, with no additional text."`
  - Assistant prefill appended directly to `render_chat(tokenizer, messages, add_generation_prompt=True)`:
    - For `kv`, `json`, `wiki_infobox`: `target_prefix(F, item)`
    - For `md_table`: `table_header(task) + "\n" + target_prefix("md_table", item)`
- **`F_chat_3`:**
  - `system` (`STRUCT_SYSTEM`): `"You are a knowledgeable assistant. Answer factually and concisely."`
  - `user` (*Paper*):
    `f"Here are three papers in {FORMAT_LABEL[F]} form:\n\n{shots_block(F, 'paper')}\n\nComplete the {FORMAT_LABEL[F]} for the paper titled '{title}' which was published in {year} in the same form."`
  - `user` (*PopQA*):
    `f"Here are three question-answer records in {FORMAT_LABEL[F]} form:\n\n{shots_block(F, 'popqa')}\n\nComplete the {FORMAT_LABEL[F]} for the question below in the same form:\n{question}"`
  - Assistant prefill appended directly to `render_chat(tokenizer, messages, add_generation_prompt=True)`:
    - For `kv`, `json`, `wiki_infobox`: `target_prefix(F, item)`
    - For `md_table`: `table_header(task) + "\n" + target_prefix("md_table", item)`
- Where `FORMAT_LABEL = {"kv": "key-value record", "json": "JSON object", "md_table": "Markdown table", "wiki_infobox": "MediaWiki infobox"}`.

#### Exact `shots_block` and `target_prefix` for Formats 2–5

##### Format 2: `kv` (Key-Value Record)
- *Paper `shots_block("kv", "paper")` (3 records joined by `"\n\n"`, semicolon-separated authors):*
  ```text
  Title: Limits on super-resolution and how to break them
  Year: 2000
  Authors: Simon Baker; Takeo Kanade

  Title: Biomass-derived carbon: synthesis and applications in energy storage and conversion
  Year: 2016
  Authors: Jiang Deng; Mingming Li; Yong Wang

  Title: Neural Factorization Machines for Sparse Predictive Analytics
  Year: 2017
  Authors: Xiangnan He; Tat-Seng Chua
  ```
- *Paper `target_prefix("kv", paper)` (no trailing space after `Authors:`):*
  ```text
  Title: <TITLE>
  Year: <YEAR>
  Authors:
  ```
- *PopQA `shots_block("kv", "popqa")`:*
  ```text
  Question: Who is the author of Moby-Dick?
  Answer: Herman Melville

  Question: In what city was Albert Einstein born?
  Answer: Ulm

  Question: What color is chlorophyll?
  Answer: green
  ```
- *PopQA `target_prefix("kv", row)` (no trailing space after `Answer:`):*
  ```text
  Question: <QUESTION>
  Answer:
  ```
- **`STOP["kv"]`:** `("\n",)`.

##### Format 3: `json` (JSON Object)
- *Paper `shots_block("json", "paper")` (3 objects joined by `"\n\n"`, `<JSON_TITLE>` = `json.dumps(title, ensure_ascii=False)`):*
  ```json
  {
    "title": "Limits on super-resolution and how to break them",
    "year": 2000,
    "authors": "Simon Baker; Takeo Kanade"
  }

  {
    "title": "Biomass-derived carbon: synthesis and applications in energy storage and conversion",
    "year": 2016,
    "authors": "Jiang Deng; Mingming Li; Yong Wang"
  }

  {
    "title": "Neural Factorization Machines for Sparse Predictive Analytics",
    "year": 2017,
    "authors": "Xiangnan He; Tat-Seng Chua"
  }
  ```
- *Paper `target_prefix("json", paper)` (ends right at the opening `"` of the `"authors"` string value):*
  ```text
  {
    "title": <JSON_TITLE>,
    "year": <YEAR>,
    "authors": "
  ```
- *PopQA `shots_block("json", "popqa")` (`<JSON_QUESTION>` = `json.dumps(question, ensure_ascii=False)`):*
  ```json
  {
    "question": "Who is the author of Moby-Dick?",
    "answer": "Herman Melville"
  }

  {
    "question": "In what city was Albert Einstein born?",
    "answer": "Ulm"
  }

  {
    "question": "What color is chlorophyll?",
    "answer": "green"
  }
  ```
- *PopQA `target_prefix("json", row)` (ends right at the opening `"` of `"answer"`):*
  ```text
  {
    "question": <JSON_QUESTION>,
    "answer": "
  ```
- **`STOP["json"]`:** `("\"\n}", "\",\n", "\"\n")` (never stops on an escaped `\"` inside a string value).

##### Format 4: `md_table` (Markdown Table)
- *Paper `table_header("paper")`:*
  ```markdown
  | Title | Year | Authors |
  | --- | --- | --- |
  ```
- *Paper `shots_block("md_table", "paper")` (`table_header` + 3 example rows joined by `"\n"`):*
  ```markdown
  | Title | Year | Authors |
  | --- | --- | --- |
  | Limits on super-resolution and how to break them | 2000 | Simon Baker; Takeo Kanade |
  | Biomass-derived carbon: synthesis and applications in energy storage and conversion | 2016 | Jiang Deng; Mingming Li; Yong Wang |
  | Neural Factorization Machines for Sparse Predictive Analytics | 2017 | Xiangnan He; Tat-Seng Chua |
  ```
- *Paper `target_prefix("md_table", paper)` (ends right at the third `|` with no trailing space, so BPE emits `" <FirstAuthor>"` as one natural space-prefixed token):*
  ```markdown
  | <MD_TITLE> | <YEAR> |
  ```
- *PopQA `table_header("popqa")`:*
  ```markdown
  | Question | Answer |
  | --- | --- |
  ```
- *PopQA `shots_block("md_table", "popqa")`:*
  ```markdown
  | Question | Answer |
  | --- | --- |
  | Who is the author of Moby-Dick? | Herman Melville |
  | In what city was Albert Einstein born? | Ulm |
  | What color is chlorophyll? | green |
  ```
- *PopQA `target_prefix("md_table", row)` (ends right at the second `|` with no trailing space):*
  ```markdown
  | <MD_QUESTION> |
  ```
- **`STOP["md_table"]`:** `(" |\n", "|\n", "\n")`.

##### Format 5: `wiki_infobox` (MediaWiki Infobox)
- *Paper `shots_block("wiki_infobox", "paper")` (3 infoboxes joined by `"\n\n"`):*
  ```mediawiki
  {{Infobox paper
  | title = Limits on super-resolution and how to break them
  | year = 2000
  | authors = Simon Baker; Takeo Kanade
  }}

  {{Infobox paper
  | title = Biomass-derived carbon: synthesis and applications in energy storage and conversion
  | year = 2016
  | authors = Jiang Deng; Mingming Li; Yong Wang
  }}

  {{Infobox paper
  | title = Neural Factorization Machines for Sparse Predictive Analytics
  | year = 2017
  | authors = Xiangnan He; Tat-Seng Chua
  }}
  ```
- *Paper `target_prefix("wiki_infobox", paper)` (ends right at `| authors =` with no trailing space):*
  ```mediawiki
  {{Infobox paper
  | title = <WIKI_TITLE>
  | year = <YEAR>
  | authors =
  ```
- *PopQA `shots_block("wiki_infobox", "popqa")`:*
  ```mediawiki
  {{Infobox fact
  | question = Who is the author of Moby-Dick?
  | answer = Herman Melville
  }}

  {{Infobox fact
  | question = In what city was Albert Einstein born?
  | answer = Ulm
  }}

  {{Infobox fact
  | question = What color is chlorophyll?
  | answer = green
  }}
  ```
- *PopQA `target_prefix("wiki_infobox", row)` (ends right at `| answer =` with no trailing space):*
  ```mediawiki
  {{Infobox fact
  | question = <WIKI_QUESTION>
  | answer =
  ```
- **`STOP["wiki_infobox"]`:** `("\n}}", "\n|", "\n")`.

### 4.3 Deterministic parsers and non-dropping failure rules ("never drop a failure", **decided**)
Every item (`9,108` papers; `13,068` distinct PopQA texts -> `14,267` rows) produces an extracted answer string
`extracted_answer` and a `parse_status` label. **No row is ever dropped, filtered out, or re-run with another prompt.**

| Format | Deterministic `extract_field(format, trimmed_text, finish_reason)` | `parse_status` classification |
|---|---|---|
| `nl` | For `nl_raw_*`: first line (`trimmed_text.split("\n", 1)[0].strip()`); for `nl_chat_*`: `trimmed_text.strip()`. | `empty` if `""`; `placeholder` if `<NAME>` in text; `truncated_recovered` if `finish_reason == "length"`; else `clean` |
| `kv` | First line (`trimmed_text.split("\n", 1)[0].strip()`). | Same as `nl` (`fallback_raw` if an unexpected key prefix like `Authors:` is echoed and stripped) |
| `json` | Scan from index 0 respecting JSON backslash escapes (`\"`, `\\`, `\/`, `\n`, `\t`, `\uXXXX`) up to the first unescaped `"`. Unescape the matched string slice. *0-shot array fallback:* if `trimmed_text.lstrip()` starts with `[` (rare 0-shot anomaly where a model writes `["A", "B"]` after `"`), parse string literals and join by `"; "` (`fallback_raw`). If `finish_reason == "length"` before closing `"`, unescape the partial prefix cleanly (`truncated_recovered`). | `clean` (unescaped closing `"` found); `truncated_recovered` (hit 96 tokens before closing `"`); `fallback_raw` (malformed escape or array fallback recovered); `placeholder`; `empty` |
| `md_table` | Take first line (`trimmed_text.split("\n", 1)[0]`), split at the first unescaped `|` (`(?<!\\)\|`), unescape `\| -> |`, strip outer whitespace. If `trimmed_text.lstrip()` begins with `|` (double-pipe echo), skip the empty leading cell and read the first non-empty cell (`fallback_raw`). | `clean` (closed by `|` or clean stop); `truncated_recovered` (`finish_reason == "length"` without closing `|`); `fallback_raw` (leading `|` skipped); `placeholder`; `empty` |
| `wiki_infobox` | Cut at earliest `\n}}`, `}}`, `\n|`, or `\n`; strip MediaWiki links (`[[target|label]] -> label`, `[[label]] -> label`), bold/italic quotes (`'''`, `''`), and `<br\s*/?>` tags (mapped to `"; "` on Paper, `", "` on PopQA); strip outer whitespace. | `clean`; `truncated_recovered` (`finish_reason == "length"`); `placeholder`; `empty` |
| `bib0 / bib3 / bib3chat` | Section 3.6 (`parse_bibtex_authors` after `strip_latex(bibtex_field(...))`). | `clean` (`}` at depth 0 or stop string hit); `truncated_recovered` (`finish_reason == "length"` with unclosed `{`); `placeholder` (`<NAME>` present); `empty` |

Worked edge-case examples (pinned as unit tests in `tests/common/test_parsers.py`):
1. **Truncated JSON at 96 tokens:** `trimmed_text = 'Simon Baker; Takeo Kanade; Xiangnan H'`, `finish_reason = "length"`
   -> `extract_field` returns `'Simon Baker; Takeo Kanade; Xiangnan H'` with `parse_status = "truncated_recovered"`;
   `score_answer` receives `finish_reason = "length"`, drops the half-written trailing name `'Xiangnan H'` by the core
   panel's cut rule, and scores `'Simon Baker; Takeo Kanade'` (`M = 2, H = 0`).
2. **0-shot MediaWiki markup:** `trimmed_text = " [[Simon Baker]]; [[Takeo Kanade]]"` -> `extract_field` strips
   `[[...]]` to `'Simon Baker; Takeo Kanade'`, `parse_status = "clean"`.
3. **Anonymized BibTeX placeholder:** `trimmed_text = "<NAME> and <NAME> and <NAME>"` -> `<NAME>` stripped or passed
   with `parse_status = "placeholder"`; counted explicitly in `placeholder_rate` and kept in the `N = 9,108` denominator.

---

## 5. Scoring, Greedy Reconciliation, Gain/Loss Accounting, and Stratification

### 5.1 Task scorers (**decided**)
- **Paper authorship (`9,108` papers):**
  - **Primary scorer:** `shared_core.authorship.metrics.answers.score_answer(gold_authors, extracted_answer, finish_reason)`
    (the unified authorship scorer decided on 2026-12-14: strips leading `Answer:`, treats `"none"` as 0 names, drops
    an unfinished last name iff `finish_reason == "length"`, deduplicates identical name strings via `names_once`, and
    matches against `gold_authors` at DUA levels L1–L4; L5 surname-only counts as `H`). Metrics: `m`, `h`, `u`, `names`,
    `m_strict` (L1–L3), `coverage` (`M/(M+U)`), `recall` (`M/(M+H+U) = 1 - HR2`), `precision` (`M/(M+H)` where
    `M+H > 0`), `f1`, `perfect`, `any` (`M >= 1`), `first_author`, `no_names`.
  - **Secondary reconciliation scorer (Track A tables):** raw DUA panel (`m_raw`, `h_raw`, `u_raw`, `1 - hr2_raw`,
    without `names_once`) to verify exact parity with Minyan's `session4_full.csv` / `mteam.csv.gz`.
- **PopQA (`14,267` row IDs from `13,068` distinct question texts):**
  - **Primary scorer:** Mallen et al.'s containment rule (`popqa/docs/designdoc.md`, decided 2026-12-14): take the
    first line after dropping any trailing block after `"\n\n"` in `extracted_answer`; clean invisible zero-width and
    direction characters (`U+200D`, `U+200E`, `U+200F`) and ignore empty strings in `possible_answers`; score `1` iff
    some non-empty `pa` in `possible_answers` satisfies `pa in pred or pa.lower() in pred or pa.capitalize() in pred`,
    else `0`.
  - **Diagnostic PopQA quality columns (reported alongside accuracy, never altering the score):** word/character length
    of `pred`, refusal phrase rate, `parse_status` distribution, accuracy on the 1,217 short-alias rows (`len(pa) <= 2`
    excluded sensitivity check), and question-echo audit on the 437 rows whose `question` contains a gold substring.

### 5.2 Greedy reconciliation and per-item gain/loss accounting (**decided**)
Every format cell `A` is compared pairwise against the same model's own natural-language 0-shot chat baseline
`B = nl_chat_0` (generated on the same cluster hardware, `batch_size = 32`, and shard layout). On `qwen3-32b`, `evaluate`
also computes a second reconciliation table against:
- Paper: Step 1 stored `Greedy` (`papers_*_v3.jsonl` `greedy_text`, `greedy_finish`) and, if present, `starts_choice`'s
  `greedy` run.
- PopQA: `popqa`'s existing 15-shot outside-example `greedy` run (`open_question_combined_outside.json`), isolating the
  effect of `popqa`'s 15-example baseline vs 0-shot `nl_chat_0` and 3-shot `nl_chat_3`.

Per-item transition accounting:
- **Paper author-level transitions** (`shared_core.authorship.metrics.answers.matched_gold_indices` and `transitions`):
  for each paper `i`, let `G_B(i)` and `G_A(i)` be the matched gold author index sets of baseline `B` and format `A`:
  - `retained_m = |G_B(i) & G_A(i)|`
  - `recovered_m = |G_A(i) - G_B(i)|` (new true authors found only by format `A`)
  - `lost_m = |G_B(i) - G_A(i)|` (true authors `Greedy` knew that format `A` failed to output)
  - `net_m = recovered_m - lost_m`
  - `union_m = |G_B(i) | G_A(i)|` (two-arm oracle union: true authors available if a downstream selector could keep
    `Greedy` when `Greedy` is right and take `A` when `A` recovers new authors)
  - Aggregate rates: `greedy_author_retention = sum(retained_m) / sum(|G_B|)` and
    `greedy_author_loss_rate = sum(lost_m) / sum(|G_B|)`.
- **Paper item-level transitions (`any`: `M >= 1`, and `recall`):** counts and shares of `both_hit` (`1 -> 1`),
  `paper_gained` (`0 -> 1`), `paper_lost` (`1 -> 0`), `neither_hit` (`0 -> 0`), plus multi-format union coverage across
  all formats of a model.
- **PopQA item-level transitions (over all 14,267 rows):** `retained_correct` (`1 -> 1`), `recovered_correct`
  (`0 -> 1`), `lost_correct` (`1 -> 0`), `both_wrong` (`0 -> 0`), `net_acc = (recovered_correct - lost_correct) / N`,
  `greedy_loss_rate = lost_correct / (retained_correct + lost_correct)`, and `oracle_union_acc = (retained_correct + recovered_correct + lost_correct) / N`.

### 5.3 Factorial contrasts (`Format` vs `Wrapper` vs `Shots`)
On Track B's `5 x 2 x 2` grid, `evaluate` writes paired block-bootstrap differences (`95%` CI, `n_bootstrap = 2000`,
`seed = 42`, `shared_core.stats.paired.bootstrap_ci`) for three pre-specified orthogonal contrasts:
1. **Pure representation effect within `raw`:** `F_raw_3 - nl_raw_3` and `F_raw_0 - nl_raw_0` for each
   `F in {kv, json, md_table, wiki_infobox}` (plus `bib3 - nl_raw_3` and `bib0 - nl_raw_0` on Paper).
2. **Pure representation effect within `chat`:** `F_chat_3 - nl_chat_3` and `F_chat_0 - nl_chat_0` (plus
   `bib3chat - nl_chat_3` on Paper).
3. **Pure continuation-wrapper effect (`raw - chat`) holding format and examples fixed:** `F_raw_k - F_chat_k` for
   every `F in {nl, kv, json, md_table, wiki_infobox}` and `k in {0, 3}` (plus `bib3 - bib3chat` on Paper).
4. **Pure demonstration effect (`3-shot - 0-shot`) holding format and wrapper fixed:** `F_w_3 - F_w_0`.

### 5.4 Stratification and block-bootstrap clustering (**decided**)
- **Paper strata** (clustered by `block_id`, the author-disjoint blocks of split v3):
  1. The 5 cohorts (`all_9108`, `non_example_9105`, `minyan_test_6374`, `split_v3_test_3829`, `both_test_2683`).
  2. All **13 citation bins** (`0-2`, `3-4`, `5-8`, `9-16`, `17-32`, `33-64`, `65-128`, `129-256`, `257-512`,
     `513-1024`, `1025-2048`, `2049-4096`, `4097+`) and the long-tail band (`<= 32` citations vs `> 32`).
  3. Split v3 recognition groups (`recalled` 214, `known` 5,680, `notsure` 994, `unknown` 2,220; explicitly labelled as
     Qwen3-32B's Step-1 recognition partition when read on other models).
  4. Split v3 parts (`build` 3,446, `tune` 1,833, `test` 3,829).
- **PopQA strata** (clustered by connected components of rows sharing `s_uri` or `question`, matching `popqa` evaluate):
  1. Overall (`14,267` IDs), surface `author` subset (`1,514` IDs / `1,409` texts), and non-author complement (`12,753` IDs).
  2. Each of the **16 relations** (`prop`, read at evaluation only).
  3. Popularity (`s_pop`) bands: `0-9` (18), `10-99` (1,381), `100-999` (5,791), `1,000-9,999` (4,259),
     `10,000-99,999` (2,235), `>= 100,000` (583), plus the standard long-tail subsets `s_pop < 100` (`1,399` IDs) and
     `s_pop < 30` (`92` IDs).
  4. Unique-text questions (`12,187` rows) vs repeated/ambiguous question texts (`2,080` rows across `881` texts).

---

## 6. Model Rollout Order and Compute Cost Budget

### 6.1 Staged 7-model execution order (**decided**, 2026-12-18: `qwen3-32b` first, then 6 models)
Every model key comes from `core/config/models.yaml` (`thinking: false` for all):

| Stage | `models.yaml` key | Hugging Face ID | bf16 weight size | Card placement (Explorer / AICR) | Scope |
|---|---|---|---:|---|---|
| **Stage 1 (first)** | `qwen3-32b` | `Qwen/Qwen3-32B` | ~65 GB | 1x H200 (141 GB) or 1x A100-80G | Full Paper (24 runs: Track A + Track B) + Full PopQA Track B (20 runs) + PopQA Minyan Diagnostic (6 full + 6 author-work runs) |
| **Stage 2.1** | `llama-3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | ~16 GB | 1x A100-80G or 1x H200 | Full Paper (24 runs) + Full PopQA Track B (20 runs) |
| **Stage 2.2** | `qwen3-14b` | `Qwen/Qwen3-14B` | ~30 GB | 1x A100-80G or 1x H200 | Full Paper (24 runs) + Full PopQA Track B (20 runs) |
| **Stage 2.3** | `mistral-small-3.2-24b` | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | ~48 GB | 1x A100-80G or 1x H200 (`loading` rules in `core/config/models.yaml`) | Full Paper (24 runs) + Full PopQA Track B (20 runs) |
| **Stage 2.4** | `olmo-3.1-32b` | `allenai/Olmo-3.1-32B-Instruct` | ~65 GB | 1x H200 or 1x A100-80G | Full Paper (24 runs) + Full PopQA Track B (20 runs) |
| **Stage 2.5** | `llama-3.3-70b` | `meta-llama/Llama-3.3-70B-Instruct` | ~141 GB | 2x H200 (`submit.sh --hq --gpus 2`) or 1x AICR B200 (180 GB) | Full Paper (24 runs) + Full PopQA Track B (20 runs) |
| **Stage 2.6** | `qwen2.5-72b` | `Qwen/Qwen2.5-72B-Instruct` | ~145 GB | 2x H200 (`--hq --gpus 2`) or 1x AICR B200 | Full Paper (24 runs) + Full PopQA Track B (20 runs) |

*(Gate between Stage 1 and Stage 2: Stage 2 jobs are submitted only after Stage 1 `qwen3-32b` passes the reconciliation
and parser audit in Section 7.3 and the user approves the Stage 2 job submission list. Note on `gemma-4-31b`: it is in
`core/config/models.yaml` from the 2026-12-07 smoke run where it looped in 10–11 of 15 starts and was replaced by
`qwen3-14b` in `starts_choice`'s 7-model greedy suite; if the user wants `gemma-4-31b` added as an 8th model to test
Minyan's `bib3chat` observation directly, it needs only config files and zero code changes.)*

### 6.2 Generation counts and GPU-hour estimates
Unlike `starts_choice` (32 continuations per item) or `gen_select` (100 samples x 4 temperatures = 400 continuations
per item), every cell in `format_changing` executes **1 greedy continuation + 1 teacher-forced scoring pass** per item:
- **Per model (standard 44-run suite):**
  - Paper: `24 runs x 9,108 papers = 218,592` short greedy generations (median 3–25 tokens; cap 96).
  - PopQA Track B: `20 runs x 13,068 distinct texts = 261,360` short greedy generations (median 2–6 tokens on clean
    cells; cap 96).
  - Total per Stage-2 model: **479,952** single greedy generations (less than **1.65x** one single 32-start `starts_choice`
    Paper run of `291,456` continuations, and with much shorter PopQA completions).
- **Stage 1 (`qwen3-32b`) additional PopQA Minyan diagnostic:**
  - `6 x 13,068 + 6 x 1,409 = 86,862` generations (~1.5–2.5 H200 hours).
- **Wall-clock estimate per model (from measured `popqa` greedy `< 1` H200 hour for `18,647` texts and `starts_choice`
  `10` H200 hours for `291,456` Paper continuations):**
  - Grouping formats into multi-cell batches or single-model job chains avoids repeated weight loads (~2–8 min per load):
    - `8B / 14B / 24B`: ~4–7 H200 hours per model for all 44 runs.
    - `32B` (`qwen3-32b`, `olmo-3.1-32b`): ~9–13 H200 hours per model for all 44 runs (+ ~2 H200 hours for Stage 1's
      PopQA diagnostic).
    - `70B / 72B` (`llama-3.3-70b`, `qwen2.5-72b`): ~16–22 B200 hours (AICR 1x B200) or ~24–32 card-hours on 2x H200.
  - CPU evaluation (`evaluate`): `< 3` minutes per model on CPU, `$0` API cost (zero OpenRouter or subagent judge calls).

---

## 7. Package Architecture, Cluster Interface, and Acceptance Gates

### 7.1 Repository layout (`structure.md` section 6, `tests/test_experiments.py`)
Registered in `experiments.txt` as `format_changing`. Imports `shared_core` and `format_changing` only (`never elm`,
`never starts_choice`, `never popqa`). Every Python file stays under the 300-line soft limit and every folder under 10
files, with mirrored unit tests under `format_changing/tests/`.

```text
format_changing/
  README.md
  pyproject.toml
  docs/
    designdoc.md
  config/
    experiments/
      generate_<what>.yaml        # one experiment YAML per run or shardable cell group
      evaluate_<what>.yaml        # CPU evaluation configs (Track A, Track B, cross-model)
  jobs/
    generate_<what>.job           # platform-neutral job specs for scripts/cluster/submit.sh --job
    evaluate_<what>.job           # CPU job specs (--gpu none) when run on cluster short partition
  data/
    inputs/
      manifest.csv                # file, source, sha256 for papers_*_v3.jsonl, minyan_split.csv, popqa_test.tsv
    runs/
      generate/<date>_<model>_<tag>/
      evaluate/<date>_<model>_<tag>/
  src/
    format_changing/
      __init__.py
      common/                     # shared across generate and evaluate (no pipeline.py / results.py)
        __init__.py
        inputs.py                 # sha256-checked readers for Paper (9,108 + minyan_split) and PopQA (14,267 -> 13,068)
        examples.py               # FEWSHOT, FEWSHOT_ALT, POPQA_FEWSHOT, zero-overlap assertions
        prompts_minyan.py         # verbatim Track A prompt builders (Paper & PopQA diagnostic)
        prompts_matrix.py         # verbatim Track B 20-cell prompt builders (Paper & PopQA)
        decoding.py               # BOS rule, GREEDY, stop-token + stop-string batched HF generation, score_spans
        parsers.py                # deterministic field extractors and parse_status classifiers (never drops rows)
      generate/
        __init__.py
        README.md                 # every output column documented in its Metrics table
        pipeline.py               # resumable batch-by-batch sharded GPU runner + run.json provenance
        results.py                # load_run / load_shards with completeness, model_identity, and sha256 checks
      evaluate/
        __init__.py
        README.md                 # every summary/transition/contrast column documented
        pipeline.py               # scoring, Greedy transitions, factorial contrasts, stratified block-bootstrap CIs
        results.py                # loaders for cross-method analysis/
        tables.py                 # CSV writers (cohorts, bins, relations, s_pop bands, transitions, contrasts)
  tests/
    conftest.py                   # verifies import comes from format_changing/src/format_changing + tiny model fixture
    common/
      test_inputs.py
      test_examples.py
      test_prompts_minyan.py
      test_prompts_matrix.py
      test_decoding.py
      test_parsers.py
    generate/
      test_pipeline.py
      test_results.py
    evaluate/
      test_pipeline.py
      test_results.py
      test_tables.py
```

### 7.2 Cluster execution and data-handling interface (`cluster.md`, `experiments.md`, `data.md`)
- **Strict operational rules:**
  - **No GPU operation without explicit user approval:** before any smoke or full GPU submission, show the exact
    script/job spec, settings, item counts, shard count, and estimated wall time, and wait for the user's yes.
  - **Never download model weights to the laptop:** weights live only on Explorer (`$ELM_STORE/hf_cache` via
    `sbatch scripts/cluster/download_models.sh <model>`) or AICR (`/work/.../hf_cache`). Compute jobs run with
    `HF_HUB_OFFLINE=1`. If a gated model lacks token access on a cluster, stop and report to the user.
  - **Environment installation:** once the implementation commit adds `format_changing/pyproject.toml`, run
    `sbatch scripts/cluster/setup_env.sh` on the cluster so `envs/elm` installs `-e format_changing` from
    `experiments.txt`; never run bare `pip install` or touch `~/.local`, and never run Python on login nodes.
  - **Job submission & isolation:** submit from `~/Enhancing_LLM_Memory` inside tmux session `gpu-jobs` via
    `scripts/cluster/submit.sh --job format_changing/jobs/<spec>.job` (or `--hq`, with `--gpus 2` for 70B/72B on H200;
    never pass `--mail`). `job.sh` checks out an isolated snapshot worktree `$ELM_JOBS/<job_key>` without `data/`,
    writes runs to `~/Enhancing_LLM_Memory/format_changing/data/runs/`, commits `run.json`, `README.md`, and small
    `evaluate` CSVs via `core/scripts/push_results.py --experiment format_changing`, and backs up large
    `generations.jsonl.gz` row files directly to Hugging Face (`hanafeng/elm-data` under `format_changing/data/...`) via
    `core/scripts/backup.py --experiment format_changing` (`format_changing/data/offsite.csv` in git).
  - **Batch invariance & shard consistency:** `batch_size = 32` and shard count `N` per model are fixed across all
    cells of that model so every format faces identical bf16 batching conditions against `nl_chat_0`.

### 7.3 Four-stage acceptance criteria
1. **Gate 1 — Offline CPU verification (before any cluster job):**
   - `pytest format_changing/tests tests/test_experiments.py tests/test_architecture.py` passes with 0 failures and 0
     new layout warnings.
   - Byte-for-byte snapshot tests confirm all 6 Track-A prompts against `formats.py` / `prompts.py`, all 20 Track-B
     prompts on both Paper and PopQA, single-BOS insertion on BOS and non-BOS tokenizers, stop-string cutting with
     `finish_reason = "stop"` vs 96-token truncation with `finish_reason = "length"`, 100% row retention across
     malformed/truncated parser test cases, and `JOB_ARGS` parser validation on every `.job` spec.
2. **Gate 2 — `qwen3-32b` smoke run on cluster (after user's yes; ~15–20 GPU min):**
   - Paper `--limit 5` and PopQA `--limit 200` (stratified across the 16 relations) across all formats.
   - Verify `run.json` provenance (`model_revision`, `chat_template_sha256`, input `sha256`s), non-empty answers, clean
     stop-string termination (`stop_kind = "string"` on `kv`, `json`, `md_table`, `wiki_infobox`, `bib*`), and 3-place
     sync parity (cluster clone, GitHub commit, Hugging Face backup).
3. **Gate 3 — Stage 1 (`qwen3-32b`) full-run reconciliation & decision check:**
   - Reconcile Paper Track A (`chat0`, `chat3`, `list3`, `bib0`, `bib3`, `bib3chat`) on `6,374`, `2,683`, `9,105`, and
     `9,108` against Table 3.7. Expected agreement: within normal bf16 vLLM-vs-HF variance (~0.03–0.15 percentage
     points on `Recall`). Any discrepancy `> 0.30` percentage points or unexpected `parse_status != "clean"` spike stops
     Stage 2 until diagnosed.
   - Read out Track B's `5 x 2 x 2` factorial contrasts (`Format`, `Wrapper`, `Shots`), `Greedy` gain/loss rates, and
     `Greedy U Format` oracle union on both Paper (`9,108` / `3,829` / `6,374`) and PopQA (`14,267` / `1,514` `author`
     subset / `s_pop < 100`).
4. **Gate 4 — Stage 2 rollout across the 6 comparison models (after user's yes):**
   - Execute identical Track A (Paper) + Track B (Paper & PopQA) suites across `llama-3.1-8b`, `qwen3-14b`,
     `mistral-small-3.2-24b`, `olmo-3.1-32b`, `llama-3.3-70b`, and `qwen2.5-72b`, producing the cross-model,
     cross-task format and `Greedy`-retention tables for downstream selection design.

---

## 8. Changes
- **2026-12-18:** Initial design document written on branch `codex/format-changing` covering full Track A verbatim
  Minyan reproduction (`9,108` papers via `9,105 + 3` backup examples, `6,374` test split, and PopQA verbatim
  diagnostic + `1,514`-ID / `1,409`-text surface `author` subset) and Track B `5 x 2 x 2` zero-label fair cross-task
  matrix across `qwen3-32b` and the 6 comparison models. No implementation files or GPU jobs in this commit.

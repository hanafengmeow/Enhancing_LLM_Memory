# pairs: Step 1 of CAA-2

One row per selected paper: the open question as Step 1 asked it (x), the true author list (y+) and the model's own
greedy answer of Step 1 (y-), each side as given and rewritten "initial. surname", with the paper's split columns and
Step 1's scores of the greedy answer (docs/designdoc.md Step 1). CPU only: the model's tokenizer for the chat template
and the token counts; no weights.

| File | What |
|---|---|
| `pipeline.py` | `run_pairs`: the experiment file, the copied inputs, the paper selection (parts, groups), the rows, the summary, the run record |
| `writing.py` | the texts of one pair: x, the repairs before rewriting (comma form, "and ", sentences), the two writings of each side, the name style, the model's own and the rewriting's repeated names, token counts |
| `results.py` | the files and every column (`PAIR_COLUMNS`, `SUMMARY_COLUMNS`), `load_pairs`, `load_summary`, the README |

Reads: `data/inputs/papers_9108.csv`, `data/inputs/step1_open_results.jsonl`, `data/inputs/split_v3.csv` (the copies
named in the experiment file; `manifest.csv` gives their sources) and `config/rewrite_corrections.csv` (the hand
corrections of rewritten values: paper_id, side, produced, corrected, reason; applied only when `produced` is what the
code produces now; under config/ because it is written by hand, not copied).
Writes: `data/runs/pairs/<date>_<model>_<tag>/pairs.jsonl`, `summary.csv`, `run.json`, `README.md`.

## Metrics

| Column | Meaning |
|---|---|
| y_plus_style, y_minus_style | initials (every first name an initial, "H. Ahn"), full (every first name written out, "Heping Zhang"), mixed, none (no names); per name by shared_core.authorship.names.has_full_first_name |
| styles_differ | 1 when the two sides' styles differ |
| y_plus_repairs, y_minus_repairs | what changed the names before rewriting, '' when nothing: comma_form:n (an answer "Surname, Given; ..." re-read from the text where Step 1's splitter cut such items at the comma), surname_initials:n (a name "Surname Initials" without a comma turned round, the initials dotted or not), and_prefix:n (a leading "and " and a trailing period removed), not_names:n (a sentence dropped, and a name cut off a sentence item at " and "; nothing invented), extracted:n (the name a dropped sentence ends with after "are" / "is" kept), trailing_period:n (the period after a last word of 3+ letters removed; "E. Yu." and "Jr." keep theirs); writing.repaired |
| y_plus_style, y_minus_style | read from the repaired names |
| y_plus_rewrite_source, y_minus_rewrite_source | rule (the code's value) or correction (the table's) |
| n_dup_y_minus | names of the greedy answer (after the repairs) that repeat an earlier one exactly, as the model wrote them |
| n_dup_rewriting | repeats the rewriting adds: duplicates of the rewritten names minus the model's own ("Wei Zhang; W. Zhang" -> "W. Zhang; W. Zhang": 1) |
| same_text | 1 when y+ and y- are the same text (a zero difference) |
| n_tokens_* | tokens of the text alone under the model's tokenizer, no special tokens added, no end token |

Refusals: a key missing or unknown in the experiment file; a part or group the split lacks; a selected paper without a
Step 1 row; a paper twice in the split or in the open rows; a run folder holding other settings; a corrections table
with other columns, an unknown side or paper, a paper and side twice, an empty reason, or a stale row; a rewritten name
on either side whose surname is only initials ("F. P", "D. H."), until the table corrects it.

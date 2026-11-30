# Gemini Audit & Handoff (2026-11-30)

Independent read-only audit of `Enhancing_LLM_Memory` (through `ef52893`), `gen_select`, `bipo`, `experimental`, `starts_choice`, and teammate Zhiqi's `jlens-authorship-recall` (`bcf7ca9`), plus concrete pre-run fixes for `starts_choice` and the two-paper roadmap.

**Status:** Active handoff for tonight's `starts_choice` test run and tomorrow's (2026-11-30) project update. All findings were verified directly from source files, raw CSV/JSONL/run cards, and live literature searches.

## Files

| File | Purpose |
|---|---|
| [audit_and_findings_2026-11-30.md](audit_and_findings_2026-11-30.md) | Code/bug audit (`AC-1`, `PE-3`, `gen_select`, `starts_choice`, `provenance.py`), confound diagnosis (`split_v3`, `floor_check`, BiPO, `bf16`, `MapPush`), and Zhiqi `bcf7ca9` synthesis (`Addendum 16/20/21`, `Decode Gap`). |
| [starts_choice_tonight_and_paper_roadmap.md](starts_choice_tonight_and_paper_roadmap.md) | Actionable pre-run checklist for tonight's `starts_choice` test run (informed by Zhiqi's `Decode Gap` and `C24` findings), zero-GPU safety-gate readout, and the two-paper roadmap (`starts_choice` + diagnostics vs `BoundaryBranch + SetSelect` on `split_v4`). |
| [raw_data_2026-11-30.md](raw_data_2026-11-30.md) | Tamir's raw (uncleaned) dataset on Hugging Face: schema, the 9k set as its subset, the old team's filters reproduced, the pool per field x citation bin next to the 9k's draw, the S2 vs OAG author-name forms, and open questions on enlarging the dataset (session raw-data, nothing decided). |

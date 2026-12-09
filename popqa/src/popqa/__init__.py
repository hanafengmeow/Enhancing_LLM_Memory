"""popqa: starts_choice's forced starts and gen_select's sampling, each followed by the model's own choice, run on
single-answer fact questions (PopQA and LongTailQA's three parts) instead of paper authorship (docs/designdoc.md).
One sub-package per step: ``greedy`` (GPU: the direct answer, the baseline), ``answer`` (GPU: 32 forced starts per
question), ``sample`` (GPU: sampled answers); the judge, merge, choose and evaluate steps come later. ``common``: the
question reader, the prompts and the model code copied from starts_choice and gen_select (the user, 2026-12-09: a
copy, so those experiments stay untouched). Imports shared_core and itself only (structure.md section 6)."""

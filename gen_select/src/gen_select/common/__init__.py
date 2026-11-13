"""Code several steps of gen-select share (structure.md section 6): the experiment-file loader, the run folder of
a run of answers (opened, finished, its shards merged) and the check of a Step 2 run that a question step reads; the
batch writer, the row schema and the shard merge are core's since 2026-11-13 (shared_core.common.answer_runs). A step imports it; it imports
no step's code, only a step's results.py (its file names, the one way to read its output: code.md "Layers")."""

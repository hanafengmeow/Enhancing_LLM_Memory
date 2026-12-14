"""final_answer: which paragraph of a names-question reply is the model's final answer, decided by readers (Claude
subagents) and never by a rule (the user, 2026-12-14). Export the replies that hold more than "none" or one clean line
of names in batches, one reader a batch, then import and check the readers' labels into a run (labels.jsonl) the score
analysis reads. CPU only; README.md."""

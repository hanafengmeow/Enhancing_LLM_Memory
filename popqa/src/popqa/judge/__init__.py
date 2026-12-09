"""The judge step (no GPU): every candidate of an answer run (and every direct answer of a greedy run) labelled as an
answer, no answer or unsure, with the answer it gives; first by rules (rules.py), the unsure ones later by a model
(docs/designdoc.md, judge: OpenRouter or Claude subagents, chosen when the full run's unsure share is known)."""

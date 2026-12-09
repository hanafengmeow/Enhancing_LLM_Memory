"""The judge step (no GPU): every candidate of an answer run (and every direct answer of a greedy run) labelled as an
answer, no answer or unsure, with the answers it gives; first by rules (rules.py), then read by Claude subagents in two
passes (review.py: what the rules leave unsure or may have cut badly, then the rule answers a list, a label, a leading
phrase or a refusal word marks; docs/designdoc.md, "The subagent review and the non-English rule")."""

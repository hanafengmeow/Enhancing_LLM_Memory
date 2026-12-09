"""The evaluate step (CPU, the one step that reads the gold answers): every question scored for the direct answer and
for the method's choice, on the main score (Mallen et al.'s rule) and the strict one, in two channels (the reply as
written; the short answer itself), and the method minus the direct answer per source with block bootstrap intervals
(docs/designdoc.md, evaluate)."""

# Scoring author lists in the "authors first" direction

**Status:** Proposed (assistant, 2026-10-19), not decided. Literature check:
[../../../literature/report_reverse_scoring.md](../../../literature/report_reverse_scoring.md) (not found for
closed-book entity recall; close work: UPR, Berglund et al., Lin et al., Calderon et al.).

Cheap check (no generation, about the gap run's cost): score log P(title | "Authors (year). ") for the gap stage's
20 candidate lists of every paper; compare its top-1 rate with the forward 38.1% per citation bin; add a
title-first variant and a shuffled-authors control.

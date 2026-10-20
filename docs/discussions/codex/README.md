# Codex: discussing the project with Codex (OpenAI's coding agent)

**Status:** Created 2026-10-19 (user). A place where the user and Codex discuss the project: the code in
[code/](code/), the research design in [design/](design/). Each sub-folder is one topic; a new topic gets a new
sub-folder with its own README.md. Nothing here is a decision until it reaches docs/decisions.md or
docs/experiment_design.md.

## Read first (Codex does not load CLAUDE.md or .claude/rules/ by itself)
1. [../../../CLAUDE.md](../../../CLAUDE.md): what the project is, the pipeline, and the "Never" list.
2. [../../../HANDOFF.md](../../../HANDOFF.md): the state; [../../experiment_design.md](../../experiment_design.md):
   the current design; [../../next_steps.md](../../next_steps.md): what comes next.
3. Before writing code: [../../../.claude/rules/code.md](../../../.claude/rules/code.md) and
   [structure.md](../../../.claude/rules/structure.md); before touching results: [data.md](../../../.claude/rules/data.md).

The "Never" list holds for Codex too: never write under ../dataset/, never read .env, no paid API call unless the
user asked for that run, never change data/external/, src/elm/vendor/, a finished run or a used split, never move or
delete project files without a plan the user approved.

## Layout

| Folder | What is discussed there |
|---|---|
| [code/data_dependencies/](code/data_dependencies/) | Which code needs data that lives only on the cluster, and what is lost if the cluster copy goes |
| [code/review/](code/review/) | Code reviews and proposed code changes |
| [design/steering/](design/steering/) | The CAA steering runs (full2_knr, full2_knr_h200), their results and variants (negatives, push positions) |
| [design/recall_states/](design/recall_states/) | Finding the model's "recalling" state: true vs made-up names in its own answers (follows ../retrieve_vs_fabricate/) |
| [design/decoding/](design/decoding/) | The true name is likely but not generated: own_margin, first-token loss, name-level choice |
| [design/reverse_scoring/](design/reverse_scoring/) | Scoring author lists in the "authors first" direction, P(title \| authors) |

## Conventions
Those of [../README.md](../README.md): English, README.md first in every folder, every item labelled Decided /
Proposed / Raised by the user / Fact, with its source and date.

---
name: add-rule
description: Use whenever the user asks to add, change or remember a rule or convention for the Enhancing_LLM_Memory project ("add a rule", "from now on always…", "remember…", "don't make this mistake again", "from now on", "always/never do X"; the user often writes these in Chinese). Decides where the rule belongs (a topic rule file, a test, memory, docs/decisions.md or nowhere), shows the exact edit, and writes it only after the user agrees. Never adds rules to CLAUDE.md.
---

# Adding a rule

1. Restate the rule in one sentence, with its reason.
2. Decide what it is. Not every "from now on" is a project rule:

| It is… | Example | Goes to |
|---|---|---|
| how Claude should talk to the user | "explain with examples" | .claude/rules/communication.md (always loaded), and Claude's memory |
| a rule a test can check | "no file over 1000 lines" | tests/test_architecture.py + one line in the topic file pointing to the test |
| where things go, naming | "figures go in the run folder" | .claude/rules/structure.md |
| how to write code | "variants are one file each" | .claude/rules/code.md |
| data, runs, splits | "splits are frozen once used" | .claude/rules/data.md |
| planning or running experiments, paid APIs | "smoke test with --limit 5 first" | .claude/rules/experiments.md |
| using the Explorer cluster | "no heavy commands on a login node" | .claude/rules/cluster.md (and, if it is a procedure step, the cluster skill) |
| where information is written | "status only in HANDOFF.md" | .claude/rules/docs.md |
| a research decision | "start with bins 257–4,096" | docs/decisions.md (not a rule) |
| a one-off event | "OpenRouter was down today" | nothing (HANDOFF.md if it changes the plan) |

3. Read the target file. If a similar rule is already there, change that line instead of adding a new one.
4. Write the rule as one line, ending with "(YYYY-MM-DD: reason)".
5. If the topic file would pass 80 lines, propose splitting it in two and updating the table in CLAUDE.md. If no topic fits, propose a new topic file with a `paths:` header plus one new row in CLAUDE.md. CLAUDE.md changes only in these two cases.
6. Show the user the target file, the section and the exact new text. Write it only after the user agrees.

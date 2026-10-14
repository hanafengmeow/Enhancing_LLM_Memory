---
name: feedback
description: Use whenever the user corrects Claude or repeats a complaint about how Claude works or explains ("I said this before", "again", "I didn't understand", "say it clearly", "no context", "off track", "from now on", "reflect on this", "you did it again"; the user often writes these in Chinese). Finds the rule or memory that should have prevented the mistake, makes it concrete with the failing sentence and the corrected one, and tells the user in one line what changed. Never skips the fix of the current answer.
---

# Learning from a correction

1. Quote the user's words. Say in one sentence what I did and what was expected.
2. Find the rule or memory that should have prevented it: .claude/rules/ (communication.md, research.md,
   working.md, the topic files) and the memory folder (feedback-working-style-hana.md).
3. If a rule exists: say why it did not work (not read, read but not applied, too vague), and make it concrete:
   add the failing sentence and the corrected one as an example on that rule's line, with the date.
   If none exists: add one with the add-rule skill (the user agrees before it is written).
4. Fix the current answer first; then end the reply with one line: which rule changed and how.
5. If the same correction comes a second time, say so, and propose a check that can catch it before sending
   (for example a line in communication.md's checklist) instead of another wording.

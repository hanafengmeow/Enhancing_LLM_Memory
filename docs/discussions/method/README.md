# Method: the method paper beyond v3 (turning facts the model recognises into facts it says)

**Status (2026-10-21):** Under discussion. The user's goal is decided: a general method for knowledge the model
learned but saw too rarely to recall, with authorship as the testbed; CAA and its analyses are v3, the baseline.
One method is proposed by the assistant and not decided: recognition-to-recall self-distillation. Nothing is coded
or run for it. Later the same day (assistant's own check): its core idea, training a model with its own judgement
of its answers, already exists (FactTune and others, method.md section 6), and it trains a module and samples
answers, which the scope (steering, no retraining, no multiple sampling) excludes; so it does not meet the goal as
it stands. The question went to Codex: [../codex/design/2026-10-21_claude_reply_to_codex.md](../codex/design/2026-10-21_claude_reply_to_codex.md).

## Files

| File | What is in it |
|---|---|
| [method.md](method.md) | The proposal: the problem, the method (verifier, reward, trained edit, training, inference), why it could work or fail, the one premise to check first, related work and what would be new, how the paper would test it, three decisions for the user |
| [record_2026-10-21.md](record_2026-10-21.md) | The user's goal in their words; the directions set aside that day and why; the last proposal of session c133bf88 and its three open points |
| [literature_check_2026-10-21.md](literature_check_2026-10-21.md) | Nine papers read in full by an agent: corrections to the morning survey, numbers worth quoting, how they compare with our testbed, the search for self-rewarded recall, and close older work it missed |

## Related
- The exchange with Codex on the same question: [../codex/design/](../codex/design/) (2026-10-21 files).
- The user's retrieve-vs-fabricate idea, a possible verifier or gate: [../retrieve_vs_fabricate/](../retrieve_vs_fabricate/).
- BiPO, whose loss the proposal uses: [../bipo/](../bipo/).

"""elm -- Enhancing LLM Memory.

Steering experiments on long-tail authorship recall, built on the
"Dreaming Up Authors" release (Zhong et al.). Package layout (lower layers
never import higher ones; see .claude/rules/code.md):

  common/       settings and paths, run folders, small file helpers
  llm/          talking to a model: load, generate, hidden states, steering hook, chat template, OpenRouter
  authorship/   the task: papers, question types, wrong MC options, shared metrics
  stages/       one folder per pipeline stage: prepare, filter, label, split, gap, vectors, steer, evaluate;
                the side stage analysis (reads any finished run)
  vendor/       code copied unchanged from the old team's repo (MIT)
  cli.py        command-line pieces shared by the scripts in scripts/
"""

__version__ = "0.1.0"

# How to start any task (always loaded)

- Before starting a task, scan the available skills (the skill list first, then the plugin catalog with SearchPlugins) for one that fits; say which one you use and why, or that none fits. (2026-10-13: user)
- If a useful skill is missing: offer one from the plugin catalog with SuggestPluginInstall; install a skill from elsewhere (e.g. GitHub) only after reading all its files and finding none of: commits or pushes on its own, telling Claude not to ask the user, sending project files or keys to an outside service, paid API calls, writes outside the project. Report what was installed. (2026-10-13: user; 2026-10-12 review found these in popular research skills)
- Decide what can run in parallel: background subagents for independent work (research, archiving, code in separate files); a multi-agent workflow when the user asks for one (e.g. expert audits) or ultracode is on. Keep the foreground free to answer the user. (2026-10-13: user)
- Parallel agents never write the same files: give each its own files, and name the rule files it must read (subagents may not load them by themselves). (2026-10-13)
- After each finished change, commit to git with a message that says what and why, and push to origin. Never commit .env, caches, or per-paper difference tensors. (2026-10-13: user)

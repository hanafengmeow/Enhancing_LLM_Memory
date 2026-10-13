# Research skills: what was reviewed, and why none can be installed as it is

Source: session C (31484938), 2026-10-11 04:41-05:10 UTC. Facts below are what the review agents and the assistant
reported; the four marked (checked) were re-checked in the files by the main assistant at 05:10.

## 1. What was reviewed

The user opened two saved short videos about "research skills" for Claude Code and asked (04:45) to watch them,
research the repos on GitHub, look for more popular and useful ones, and judge them for later use in this capstone.
The first video listed 11 repos in 6 categories; the second was about Supervisor-Skills. The assistant read the video
frames one by one and got star counts with the GitHub CLI on 2026-10-11.

| Category (video 1) | Repo | Stars | License (as reported) |
|---|---|---|---|
| 1 End-to-end automated research | Imbad0202/academic-research-skills ("ARS") | 51,224 | CC BY-NC 4.0 (GitHub: NOASSERTION) |
| | wanshuiyin/Auto-claude-code-research-in-sleep ("ARIS"; 88 skill folders) | 17,247 | MIT |
| 2 Topics and novelty | HKUSTDial/Supervisor-Skills | 8,890 | CC BY-NC-SA 4.0; per-file licenses differ |
| | WUBING2023/PaperSpine | 5.9k | - |
| 3 AI for science | K-Dense-AI/scientific-agent-skills | 48k | MIT |
| | brycewang-stanford/Auto-Empirical-Research-Skills (social science) | 4.6k | - |
| 4 Figures | LigphiDonk/academic-figure-generator | 2.6k | - |
| 5 Writing and layout | Yuan1z0825/nature-skills | 47k (47.2k) | Apache-2.0 |
| | Master-cai/Research-Paper-Writing-Skills | 7,379 | MIT |
| 6 Trustworthy research assistants | Orchestra-Research/AI-Research-SKILLs | 13,430 | MIT |
| | 199-biotechnologies/claude-deep-research-skill | 1,178 | not stated |

Also reviewed: anthropics/skills (180,368 stars; official, general purpose), google-deepmind/science-skills,
Weizhena/Deep-Research-skills (2,328), lingzhi227/agent-research-skills (391), saidsurucu/literature-review-skills
(about 14), SNL-UCSB/paper-writing-skill (about 234), Imbad0202/academic-research-skills-codex (about 12.5k).
The assistant warned (04:49) that tens of thousands of stars in under a year may be partly inflated; judge content.

How: four read-only review agents (no clone, no install, nothing run; files read through `gh api`), 04:56-05:09:
(1) ARIS; (2) Orchestra + anthropics/skills + google-deepmind/science-skills; (3) writing and idea skills (Supervisor,
Master-cai, PaperSpine, academic-figure-generator, SNL-UCSB, nature-skills); (4) pipeline and deep-research skills
(ARS and its codex version, K-Dense, the four deep-research repos, brycewang). Their full reports were saved only in
a temporary folder of session C and are not copied here.

## 2. Four problems shared by most of these repos (C 05:10)

- **Acting without asking:** fully automatic by default, text that says "do not ask the user", self-scheduled tasks.
- **Spending money or sending data out:** reviews go to paid GPT or Gemini by default; ARIS `experiment-audit` hands the
  whole project folder, `.env` included, to Codex.
- **Changing the environment:** `git push`, `pip install` into system Python or the cluster home, edits to CLAUDE.md
  and settings.json, SessionStart hooks that inject instructions into every session of every project.
- **Licenses:** Supervisor-Skills and ARS forbid commercial use (NC), so their files cannot go into the repo that is
  made public on 12/8.

## 3. Concrete reasons, repo by repo

| Repo | Reasons it cannot be installed as is |
|---|---|
| ARIS | (checked) 28 skill files say "Do NOT ask the user for permission" (the ARIS agent had counted about 15 with "just do it silently"); (checked) `run-experiment` runs `git add -A && git commit && git push`; reviews default to a paid model through Codex; AUTO_PROCEED=true and human checkpoints off by default; GPUs via SSH + screen, no sbatch; installs into remote or home folders (`~/.aris_queue`, remote `pip install`); `experiment-audit` gives Codex the whole project folder, `.env` included; `result-to-claim` writes progress into CLAUDE.md and `install_aris.sh` adds an ARIS block to it; a meta-logging hook overwrites `.claude/settings.json` and logs commands and prompts to `~/.aris`; `alphaxiv` fakes a browser user agent to get past 403; `deepxiv` writes a token into `~/.env`. Its "research while you sleep" loop cannot work on Explorer: password-free SSH, a daemon on the login node, `nvidia-smi` instead of Slurm, in-place changes of results, all permissions open. |
| Orchestra | Its 4 interpretability skills are outdated or wrong: nnsight's `.output[0]` silently takes batch item 0 and its generation-time intervention is wrong; TransformerLens 4.0 removed `HookedTransformer.from_pretrained`; SAELens uses the v5 API (now v6); the pyvene steering tutorial never passes its vector into the model. (checked) autoresearch says "Do not ask the user for permission" and "Never stop", requires a 20-minute `/loop` and creates top-level folders. The README has a line telling AI agents to read an outside URL and follow it. Paid or outside services: academic-plotting uses Gemini, nnsight NDIF remote runs, lm-eval docs use OpenAI/Anthropic (and suggest `echo $OPENAI_API_KEY`), SAELens W&B; this agent also listed OpenAlex as billed per request (see admin/ for the conflict). The npx installer clones and symlinks into every coding agent. No skill on CAA, RepE, steering or Slurm. |
| anthropics/skills, google-deepmind/science-skills | skill-creator's eval scripts write temporary files into the project's `.claude/commands/` and start `claude -p` sub-sessions in the project; docx/pdf/pptx/xlsx have a proprietary license. DeepMind's uv skill runs `curl … \| sh` into `~/.local/bin` (against the cluster rules); its arXiv skill writes `.licenses/` into the project root. |
| ARS (academic-research-skills) | (checked) license CC BY-NC 4.0. The plugin adds a SessionStart hook (routing text in every session, update checks on GitHub) and a PreToolUse hook that runs system python3 before every Write, Edit and Bash; caches in `~/.cache/ars/`; SETUP.md says to export `ANTHROPIC_API_KEY` (switches Claude Code to paid API billing); `ARS_CROSS_MODEL` can send the whole manuscript to OpenAI or Google. Its citation check matches titles only. |
| K-Dense scientific-agent-skills | 6 skills tell the agent to add K-Dense's own paper to the user's references; 2 default to paid services (Parallel, OpenRouter). Its checker is DOI-only, so NeurIPS/ICLR papers without a DOI cannot be verified. |
| Supervisor-Skills | (checked) CC BY-NC-SA 4.0, and the per-file licenses disagree (some say CC-BY-4.0). Defaults to IEEE-numbered citations; its deep-research answers in the language of the question; "15-25 references" density targets. |
| PaperSpine | A bundled runtime (26-56 MB), auto-updates on every call, unsigned macOS build, writes `~/.paperspine5` and `~/.claude/skills`, pre-authorises any shell command. |
| academic-figure-generator | A web platform needing Anthropic and NanoBanana API keys; routes through a third-party relay (`api.keepgo.icu`) by default. |
| SNL-UCSB paper-writing-skill | "Zero hedging" (always strong claims), no citation check, a trigger broad enough to take over all writing. |
| nature-skills | The README sells GPT/Claude top-ups and pre-registered accounts; a SessionStart hook auto-updates from upstream; a paid OpenRouter image route; a downloader asks the agent to click reCAPTCHA; one file is identical to Master-cai's without credit; 47.2k stars in about 5.5 months but 59 watchers and 35 issues (odd, not proof of fake stars). |
| Master-cai | MIT and solid, but CV-focused and without a citation check; the upstream notes it is built from have no license. |

General limits of citation checkers (C 05:10): most only prove that a paper exists; authors, year and venue need a
separate check; many NeurIPS/ICLR papers have no DOI.

## 4. Verdict table (C 05:10)

| Repo / skill | Verdict |
|---|---|
| Orchestra's 4 interpretability skills | Skip; our own PyTorch hook (`src/elm/llm/hooks.py`) is better |
| Supervisor `paper-writer` citation flow ("model memory is never a source"; a fresh subagent checks each reference; five verdicts) | Borrow the idea |
| Supervisor `intro-drafter` / `deep-research` / `paper-polish` | Borrow the idea, with changes: English output, no reference-count targets, add an "empirical study" paper type (most of our results so far are null effects) |
| ARIS `experiment-plan` / `result-to-claim` / `experiment-audit` | Borrow the idea (MIT, can be rewritten) |
| ARIS `citation-audit` / `paper-claim-audit` | Borrow the idea, with a zero-context read-only Claude subagent instead of a paid reviewer |
| K-Dense `paper-lookup` (18 free scholarly APIs, Python standard library, no keys) | Usable after one edit (delete the part that asks to cite K-Dense) |
| ARS reviewer | Maybe, only in the personal skills folder, never as the plugin |
| Anthropic `doc-coauthoring` | Borrow the workflow |
| PaperSpine, academic-figure-generator, nature-skills, autoresearch, the ARIS installer, the deep-research skills | Skip |

## 5. Mistakes and corrections in that session

- The assistant first said to keep using "your institution's LibKey" for citation checks (04:49). The user asked "啥是我们
  机构的 libkey?" (what is our institution's LibKey?). The assistant explained (04:57): LibKey (Third Iron) finds
  full-text links through a library's subscriptions; the organisation's admin asks for the "Scholarly Full Text
  Article Access with LibKey" connector, but that connector was not connected in the session, so the earlier advice
  was wrong. Free alternatives named: Crossref/DOI, Semantic Scholar, OpenAlex, arXiv.
- At 08:33 on 10/12 the assistant said it was "not sure" whether the random vector's norm matched the CAA vector.
  Session A (78154130) had already found on 2026-10-08 (22:39 UTC) that random0 matches only one_swap_mean's norm,
  not all_swap_mean's.

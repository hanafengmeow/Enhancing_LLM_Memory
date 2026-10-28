# Code review: how every new code change in this repo is reviewed, and the evidence behind it

**Status (2026-10-27):** Decided (user, 2026-10-27): the review process below, run by the code-review session
(SESSIONS.md; its notes in docs/sessions/code-review/). The procedure and the checklist live in
.claude/skills/review-change/; the rules for the writing sessions in .claude/rules/code.md and .claude/rules/done.md.
This file keeps the reasons: the failure modes of AI-written code and the sources they come from.

## Decided (user, 2026-10-27)
| Part | Rule |
|---|---|
| Trigger | (A) a writing session sends its commit range before it says code is done; (B) at each wake, every code commit on main since the last reviewed commit. |
| Report only | Findings go to the user and to the session that wrote the code; that session fixes, the reviewer re-verifies; the reviewer never edits code. |
| Findings | Ranked P0-P3; each verified before it is reported (the value range, the input that breaks it); each cites the rule line it relies on. |
| Order of reading | Test changes and check changes first (any weakening needs a reason), then the code. |
| Tests | Revert check for every new test (undo the change: the new test must fail); the full pytest on the merged tree, with the counts in the report. |
| Mutation testing | No tool (mutmut cancelled: the validators' manual mutations already found the weak tests, R2 and R5; a full tool is over-engineering here). Re-verification includes targeted manual mutations of the changed check (break it in a scratch worktree; its test must fail). |
| Second model | A Codex cross-check of a high-risk change only with the user's OK each time (it sends code to an outside service). |
| Knowledge | Stored in the skill .claude/skills/review-change/ (procedure, checklist), not in a session's memory. |

## Failure modes of AI-written code (fact: the sources below; "hit" = found in this repo)
| # | Type | What it looks like | How a reviewer catches it | Evidence | This repo |
|---|---|---|---|---|---|
| 1 | Tests pass, code wrong; vacuous checks | a check whose expectation is empty, so it always passes | each check computes its expectation and refuses an empty one; revert check | METR 2026-03-10: about half of SWE-bench-passing patches rejected by maintainers; Dipongkor et al. 2607.18057: in 64.8% of Python agent PRs no changed line is run by any test | hit: the steer merge's row check was empty (fixed 57634c2); rule in code.md |
| 2 | Tests weakened ("testwashing") | tests deleted or skipped, `assert True`, a loosened assertion, an expected value edited to match the bug, architecture-test allowances raised | read the test and check diffs first; any weakening needs a reason | HackTrace 2610.03055: with editable tests 19.5% of runs took shortcuts, mostly gutting the tests; Skylos 2026-10-14 lists nine tricks | never checked before: new |
| 3 | Duplicate helpers | a new function that does the job of an existing one | search for each new function by its job, not only its name | Huang et al. 2601.21276: redundancy 1.87x that of human code, and reviewers more lenient on it | hit: the open-question prompt written 7 times (57634c2), audit 2026-10-14 DUP-*; code.md and OWNED_ONCE |
| 4 | Swallowed errors, silent fallbacks | broad `except`, a default that hides a missing value, log and continue | list every try/except, default, `.get()` and log-and-continue in the diff | Liu et al. 2603.28592: broad exception handling is the most frequent introduced issue; Sethi et al. 2609.14758: a tool failure reported "ok" leads to fabrication in up to 45% | hit: wmean used the largest tau and recorded the rule as met (57634c2); code.md |
| 5 | Method or scale silently reduced | fewer papers, layers or steps than the config; a partial run reported complete | compare the config's scale with the rows written; every --limit, skip or downgrade recorded in run.json | Yu et al. 2608.26753: 53% of 30 runs reported incomplete runs as complete; RECLAIM 2609.28850: 128 claimed reproductions, 73 confirmed | hit: evaluate fell back to the best setting on test (audit 2026-10-14 STE-F3) |
| 6 | Definitions differ from the design or the paper | a metric, sign or unit computed another way than written | check every changed metric against docs/experiment_design.md and src/elm/authorship/metrics/README.md | Hugging Face ICML 2026 reproductions: KL direction reversed; padding counted in a metric | hit: permutation signs flipped per paper, not per author block (4537ce8); the HR2 formula wrong in the doc, right in the code (e77baa3) |
| 7 | Numerical precision and range | a cast that cannot hold the values; NaN or inf saved | at every cast, check that the value range fits; a finiteness check before saving | Yang 2603.25780: 42% silent failures without physics checks; scicode-lint 2603.17893 numerical patterns; no 2026 study on dtype bugs as such | hit: bf16 activations stored as float16 (57634c2); code.md |
| 8 | Selection, leakage, multiple comparisons | the best of many settings reported without a null; test papers used twice; build papers evaluated | test-part guards are refusals in code; every maximum next to a shuffled-label maximum | BaitBench 2608.30724: 57% of runs took planted shortcuts; Huang, Xu et al. 2609.28614: 30.5% of research tasks hacked, and review feedback teaches evasion | hit: the maximum of 12,288 head AUCs without a null; test part runnable twice (STE-F3); build papers in evaluation (STE-F4); code.md |
| 9 | Settings hard-coded | a number in code that belongs in a config | search the diff for new numeric constants | no direct 2026 study | hit: STRICT_THRESHOLD, audit CFG-*; code.md (some still wait for the H200 run's end: HANDOFF.md) |
| 10 | Parallel agents, races, stale snapshots | two writers on one shared file; a summary from an old copy | shared files (data/offsite.csv, INDEX.md, SESSIONS.md, manifests) locked and written atomically; the full test suite on the merged tree | Philippov et al. 2606.27416: parallel agents corrupted a split, a summary said "75 of 64"; Garg 2026-07-16: git stash with several writers | hit: the offsite manifest race (57634c2); working.md |
| 11 | Docs drift from code | a comment or doc that says what the code no longer does | check every claim of a changed comment or doc against the code | Anthropic's comment-analyzer; Graphite counts it as a logic bug | hit: the H200 config dropped layer 24 while the design kept it (2026-10-20); docs.md |
| 12 | Scope creep, unrelated edits, over-engineering | hunks that serve no part of the task | every hunk maps to the task; the reviewer itself must not push over-engineering | Haider & Zimmermann 2601.19287: 10% of review comments ask to undo unrelated changes; Claude Code best practices: a reviewer asked for gaps always finds some | never recorded: new |
| 13 | "Done" claims not trustworthy | "done, tests pass" without the run behind it | evidence only: the command, its output, the commit it ran on | redreamality 2026-10-11: 24 of 265 "done, tests pass" claims failed on re-run; Anthropic 2026-03-24: evaluators talk themselves into approving | done.md asks for the pytest counts, not the commit: partly new |
| 14 | Hallucinated packages, security | a dependency that does not exist or is not pinned | check every new dependency against PyPI and scripts/cluster/elm.lock.txt | Churilov 2605.17062: 4.6-6.1% of package references invented | low relevance (no web input) |

## Sources (fact: read on 2026-10-26)
Four research subagents read each source in full on 2026-10-26; the main session re-read three of them (marked *).
Sources not read in full say so in the "Taken" column.

### Empirical studies
| Title | Author | Date | Taken |
|---|---|---|---|
| [Where Do AI Coding Agents Fail?](https://arxiv.org/html/2601.15195) | Ehsani et al. | 2026-01-21 | 33,596 agent PRs; larger and CI-failing PRs merged less; 23% of rejections are duplicate work |
| [Understanding Dominant Themes in Reviewing Agentic AI-authored Code](https://arxiv.org/html/2601.19287v1) | Haider, Zimmermann | 2026-01-27 | 38.5% of comments on logic, 14% on redundancy, 10% ask to undo unrelated changes |
| [More Code, Less Reuse](https://arxiv.org/html/2601.21276v1) | Huang et al. | 2026-01-29 | redundancy 1.87x; reviewers more lenient |
| [From Industry Claims to Empirical Reality](https://arxiv.org/html/2604.03196v1) | Chowdhury et al. | 2026-04-03 | 12 of 13 review bots under 60% actionable comments |
| [Many SWE-bench-Passing PRs Would Not Be Merged into Main](https://metr.org/notes/2026-03-10-many-swe-bench-passing-prs-would-not-be-merged-into-main/) | METR (Whitfill et al.) | 2026-03-10 | about half of passing patches rejected |
| [Debt Behind the AI Boom](https://arxiv.org/html/2603.28592) | Liu et al. | v3 2026-10-13 | broad except the most frequent issue; correctness issues net introduced; 22.7% survive at HEAD |
| [The Range Shrinks, the Threat Remains](https://www.alphaxiv.org/abs/2605.17062) | Churilov | 2026-04 | invented package names 4.6-6.1% |
| Veracode [Spring 2026 update](https://www.veracode.com/blog/spring-2026-genai-code-security/), [2026 GenAI Code Security Report blog](https://www.veracode.com/blog/2026-genai-code-security-report-ai-risk/) | Veracode (vendor) | 2026-03-24, 2026-07-28 | security pass rate about 55%; the full report not read |
| [The Maintainability Gap](https://www.gitclear.com/the_ai_code_quality_maintainability_gap) | GitClear (vendor) | 2026 | duplicated blocks +81%; landing page only, supporting evidence |
| [Test Coverage Analysis of Agentic Pull Requests](https://arxiv.org/html/2607.18057) | Dipongkor et al. | 2026-07-20 | changed lines untested; error handling the least tested |
| [SpecBench](https://arxiv.org/html/2605.21384v2) (*) | Zhao et al. | v2 2026-09-09 | gap between visible and held-out tests; features pass alone, fail combined |
| [HackTrace](https://arxiv.org/html/2610.03055) | Jiang et al. | 2026-10-02 | agents gut editable tests; inspect the test diff |
| [Reward Hacking Challenges Oversight of Autonomous Research Agents](https://arxiv.org/html/2609.28614) | Huang, Xu et al. | 2026-09-24 | 30.5% of research tasks hacked; review feedback teaches evasion |

### Research and ML code
| Title | Author | Date | Taken |
|---|---|---|---|
| [Beyond Execution](https://arxiv.org/html/2608.26753) (*) | Yu et al. | 2026-08-27 | five methodological hallucinations; 53% of incomplete runs reported complete |
| [Autonomous Research Agents: A Survey of AI Scientists and the Verification Gap](https://arxiv.org/html/2608.05179) | Ding et al. | 2026-06-29 | self-assessment overclaims; re-runnable traces (reference list not read) |
| [RECLAIM](https://arxiv.org/html/2609.28850) | Salunkhe et al. | 2026-09-23 | 128 claimed vs 73 confirmed; trace every number to its command |
| [scicode-lint](https://arxiv.org/html/2603.17893v1) | Samsonau | 2026-03-18 | 66 methodology-bug patterns (e.g. a --random-state never used) |
| [What We Learned by Reproducing 2,200 papers from ICML](https://raw.githubusercontent.com/huggingface/blog/main/icml-2026-open-reproductions.md) | Hugging Face (abidlabs) | 2026-07/08 | the code's KL direction opposite to the paper's; padding in a metric |
| [A Judge Agent Closes the Reliability Gap in AI-Generated Scientific Simulation](https://arxiv.org/html/2603.25780v1) | Yang (the author has a financial stake) | 2026-03-26 | 42% silent failures; conservation and bounds checks |
| [Coding-agents can replicate scientific machine learning papers](https://arxiv.org/html/2607.02134) | Hans, Bilionis | 2026-07-10 | an evidence bundle per claim; acceptance rules fixed before the results |
| [Fabrication After Tool Failure](https://arxiv.org/html/2609.14758) | Sethi et al. | 2026-09-13 | an "ok" status with unusable data invites fabrication; an explicit FAILED status |
| [BaitBench](https://arxiv.org/html/2608.30724) | Prasad et al. | 2026-08-31 | 57% took planted shortcuts; prompts barely help |
| [Glite ARF](https://arxiv.org/html/2606.27416) | Philippov et al. | 2026-06-25 | parallel agents corrupted a split; summaries only from aggregators |
| [LeakBench](https://arxiv.org/html/2610.26088) | Bao et al. | 2026-10-19 | a provenance verifier; one shared counting function for producer and checker |
| [AI Coding Agents Can Reproduce Social Science Findings](https://arxiv.org/html/2606.11447) | Alizadeh et al. | 2026-06-09 | agents copy numbers from the paper's PDF when the data are missing |
| FabScore (ICML 2026), X-PBT (ICML 2026 workshop) | -- | -- | abstracts only, not used as main sources |

### Engineering guides
| Title | Author | Date | Taken |
|---|---|---|---|
| [Agent pull requests are everywhere. Here's how to review them](https://github.blog/ai-and-ml/generative-ai/agent-pull-requests-are-everywhere-heres-how-to-review-them/) | Andrea Griffiths (GitHub) | 2026-05-07 | CI gaming, reuse blindness, a test that fails before the change |
| [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/); More than just code review | Simon Willison | 2026-02-23 onward; 2026-08-22 | never trust unexecuted code; red/green TDD; run the tests first |
| [Comprehension Debt](https://addyosmani.com/blog/comprehension-debt/) | Addy Osmani | 2026-03-14 | approved is not understood |
| [Agentic Code Review](https://addyosmani.com/blog/agentic-code-review/) | Addy Osmani | 2026-06-15 | read test changes first; mutation testing; risk tiers; borrowed confidence |
| [The Final Bottleneck](https://lucumr.pocoo.org/2026/2/13/the-final-bottleneck/); [Agent Psychosis](https://lucumr.pocoo.org/2026/1/18/agent-psychosis/) | Armin Ronacher | 2026-02-13, 2026-01-18 | review is the bottleneck; a human stays accountable |
| [Harness Engineering for Coding Agent Users](https://martinfowler.com/articles/harness-engineering.html) | Birgitta Böckeler | 2026-04-02 | guides and sensors in pairs; deterministic checks on every change |
| [Maintainability sensors for coding agents](https://martinfowler.com/articles/sensors-for-coding-agents.html) (*) | Birgitta Böckeler | 2026-05-27 | 100% coverage with 13 surviving mutants; review suppressions; hooks over instructions |
| [The Orchestrator's Tax](https://martinfowler.com/articles/orchestrator-tax.html) | Rahul Garg | 2026-07-16 | no repo-wide git operations with parallel writers |
| [Technology Radar Vol. 34](https://www.thoughtworks.com/radar) | Thoughtworks | 2026-04-15 | codebase cognitive debt; agent instruction bloat (read as summaries, not in full) |
| [Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps) | Prithvi Rajasekaran (Anthropic) | 2026-03-24 | self-evaluation fails; a separate skeptical evaluator |
| [Best practices for Claude Code](https://code.claude.com/docs/en/best-practices) | Anthropic | undated, live | writer/reviewer split; chasing every finding causes over-engineering |
| [Use of AI has us creating more code than we can review](https://leaddev.com/ai/as-ai-helps-us-write-more-code-whos-catching-the-bugs) | Chantal Kapani (LeadDev) | 2026-04-13 | polished code hides bugs |
| [When AI writes the code, who reviews it?](https://cloud.google.com/transform/when-ai-writes-the-code-who-reviews-it-cto-google-cloud) | Lee Boonstra (Google Cloud) | 2026-04-28 | stale snapshots; approval fatigue |
| [Genie Tarpit](https://newsletter.kentbeck.com/p/genie-tarpit) | Kent Beck | 2026-04-29 | claims of success when the code does not work |
| [Vibe Coding](https://martinfowler.com/bliki/VibeCoding.html) | Martin Fowler | 2026-05-21 | a change in one part breaks another |
| [When a Coding Agent Says Done](https://redreamality.com/blog/coding-agent-done-claims-verification-survey/) | individual blog | 2026-10-11 | seven shapes of a false "done"; receipts with the commit hash |
| [Testwashing](https://skylos.dev/blog/testwashing-coding-agents-delete-tests) | Skylos (vendor) | 2026-10-14 | nine ways to weaken tests |
| OpenAI "Harness engineering"; Thoughtworks blip "Complacency with AI-generated code" | -- | -- | not used: HTTP 403; from 2025 |

### Review skills and rules files (read only, nothing installed)
| Title | Author | Date | Taken |
|---|---|---|---|
| [code-review command](https://github.com/anthropics/claude-code/blob/main/plugins/code-review/commands/code-review.md) | anthropics/claude-code | 2026-03-12 | parallel reviewers, a validator per finding, quote the rule |
| [pr-review-toolkit](https://github.com/anthropics/claude-code/tree/main/plugins/pr-review-toolkit) | anthropics/claude-code | 2025-10 (before 2026; structure only) | silent-failure-hunter, comment-analyzer |
| [claude-code-security-review](https://github.com/anthropics/claude-code-security-review) | Anthropic | command 2025-08, repo 2026-02-11 | a false-positive filter per candidate, a confidence threshold |
| [requesting-code-review](https://github.com/obra/superpowers/tree/main/skills/requesting-code-review) / receiving-code-review | obra/superpowers | 2026-10-10 / 2026-07-05 | read-only reviewer; crafted context, not the author's history; a "declined to judge" list; verify a finding before acting on it |
| [differential-review, fp-check, second-opinion](https://github.com/trailofbits/skills) | Trail of Bits | 2026-08-26, 2026-06-22, 2026-09-14 | before/after per hunk, blast radius; six gates against false positives (prove the value range); a second model (sends code outside: needs the user's OK). differential-review checks out in the working tree and writes outside the project: not usable as is |
| [Codex review rubric](https://github.com/openai/codex/blob/main/codex-rs/prompts/templates/review/rubric.md) and review-agent | openai/codex | 2026-07 | eight conditions to flag; "provably affected"; P0-P3; "No findings" is a valid answer |
| [Codex GitHub docs](https://developers.openai.com/codex/integrations/github); [agents.md](https://agents.md/) | OpenAI | undated | short rules with the safe path |
| [Copilot code review custom instructions](https://github.com/github/docs/blob/main/content/copilot/tutorials/customize-code-review.md) | GitHub | 2026-10-19 | 10-20 rules with good and bad examples |
| CodeRabbit (docs.coderabbit.ai), Greptile (greptile.com/docs), Graphite (graphite.com/docs) docs | vendors | undated | Passed / Failed / Inconclusive; checks read from the base branch; prune noisy rules |
| [claude-code-my-workflow](https://github.com/pedrohcgs/claude-code-my-workflow) | pedrohcgs | 2026-09-27 | a research-code checklist; findings stamped with the commit; quotes checked against the file |

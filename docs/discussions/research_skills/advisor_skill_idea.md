# Research skills: the user's answers and the "research-method advisor" idea

Source: session C (31484938), 2026-10-11 04:55 UTC to 2026-10-12 08:33 UTC.

## 1. The user's four answers

| Answer | The user's words | Label |
|---|---|---|
| No paid API; queue the work on the cluster | "我们不需要付费 api 吧？排着 cluster资源就好了" (we don't need a paid API, right? just queue for cluster resources) | Decided (user, 2026-10-11 04:55) |
| Writing happens in the user's Google Doc; no writing folder in the repo | "写作好像就是在我的 goggle doc 里就可以了？" (writing can just be done in my Google Doc?); the assistant agreed | Decided (user, 2026-10-12 08:33) |
| Citation checking can wait | "这个可以不那么急？先弄好也不是不行" (this need not be so urgent? doing it early is fine too) | Decided (user, 2026-10-12): not urgent |
| Discuss before acting | "先不要动手 先和我讨论好我为什么需要这些 skill" (don't do anything yet; first discuss with me why I need these skills) | Decided (user, 2026-10-12) |

The user's real need (2026-10-12 08:33):

> 我的初衷是由于我没有做 research经验 实验设计是否合理 是不是变量控制的好等等很多问题 我都没有经验 我想要有点做研究的一些
> 体系或者思想作为 skill 来有点指导？
> (My original reason: I have no research experience. Whether an experiment design is sound, whether the variables
> are well controlled, and many other questions: I have no experience with them. I want some system or way of
> thinking about doing research, as a skill, to guide me.)

## 2. The assistant's earlier plan (Proposed (assistant, 2026-10-11 05:10)), partly overtaken

- Install no third-party repo. Rewrite the good ideas as 2-3 short skills of our own, with credit: (1) citation check
  (Supervisor's flow + K-Dense's free APIs + an author/year/venue check), to be done first because D3 was 4 days
  away; (2) experiment plan and claim check in the ARIS format; (3) writing workflow (Intro and Related Work drafting
  in English; every number traced to a run id).
- Asked where writing files should go and whether to start with (1). The user's answers above changed both: writing
  stays in the Google Doc and citation checking is not urgent.
- What "the ARIS format" means (explained 08:33): before running, write the claim; the method (variables, data,
  controls); which result supports the claim; which result refutes it. Example: claim "CAA vectors improve author
  recall, and not every added vector does"; method "layers 24-29, α 1-4, CAA against N random vectors"; support "CAA is
  above the whole random distribution"; refute "CAA falls inside the random range".

## 3. The research-method advisor skill (Proposed (assistant, 2026-10-12 08:33), not decided)

Finding behind it: the popular repos mostly teach "how to produce a paper" (search, write, plot, review). Teaching "how
to do research right" appears only in scattered pieces: ARIS's experiment plan and claim check; "fix the plan before
seeing results" in Orchestra's autoresearch; the statistics reporting rules of nature-skills (n counts independent
units; report uncertainty).

The assistant's examples from the project's state at that time:

| Method question | Our case on 2026-10-12 |
|---|---|
| Are the controls enough? | Only one random vector (random0); it reached +2.0 at layer 39, α 8, above CAA's best +1.0. One random vector cannot show how much random vectors vary; dozens are needed for a random distribution. |
| Multiple comparisons | 64 layers x 4 α x 3 vectors = 768 settings; the best one is biased upward. Choose settings on tune only, then measure once on test (377 papers). |
| Effect size vs noise | +0.2 to +1.0 against a baseline of -52.3 on 94 papers may be noise; bootstrap per paper for confidence intervals. |
| Variable control | Is the random vector's length matched to the CAA vector's? "Not sure, check the code" (but see the correction in [skills_review.md](skills_review.md), section 5). |
| How strong a claim | At most: "a weak signal at layers 24-29, not yet separated from the random control"; not "steering works". |

What the skill would do:
1. **Before an experiment:** walk through a checklist: research question and hypothesis; which result would change
   your mind; independent, dependent and control variables; baselines and controls (enough of them? matched?); the
   data split (which part chooses settings, which part is measured once); statistics (confidence intervals, seeds,
   multiple comparisons); loopholes (data leakage, does the metric measure what we want, prompt sensitivity).
2. **After results:** judge the strongest claim the data supports, to avoid overclaiming.
3. **Record every decision** in docs/decisions.md, so the final report can explain each choice.
4. **When needed:** start a fresh, zero-context subagent as an adversarial reviewer of the design.

Caveat given by the assistant: the skill makes it ask these questions every time and builds a habit, but it does not
replace the advisor; key design choices should still go to the professor.

## 4. Three open questions (asked 2026-10-12 08:33; not answered in the sources)

1. Is this the direction you want, or do you also want more "way of thinking" content, such as how to choose a topic
   and how to judge whether a result is worth pursuing?
2. Which questions are you least sure about? (to order the work by the user's pain points)
3. Shall we first take the table above and walk the HANDOFF decision "what to do next" through it completely,
   without writing any file, so you can see whether this kind of guidance helps before deciding on a skill?

## 5. Since then (Fact)

On 2026-10-13 the repo got two always-loaded rule files: `.claude/rules/research.md` (rules for planning and
discussing research, with sources such as Platt 1964, Chamberlin 1890, Nosek et al. 2018, Klein 2007) and
`.claude/rules/working.md` (scan skills first; install an outside skill only after reading all its files and finding
none of: commits or pushes on its own, telling Claude not to ask the user, sending project files or keys out, paid API
calls, writes outside the project). The sources do not say whether these replace the advisor-skill idea.

# Talking to the user (always loaded)

Check every line of a reply against this list before sending it.

- Every reply to the user is in Chinese (repository docs and code stay in English), and it is written once: in a turn that shows the app's next-step box (wrap_up), the whole answer goes above the box and nothing at all is written after the call. (2026-10-14: user, third time: "Why do you always answer my questions twice?", "Why do you answer me once in Chinese and once in English??"; the answer had been repeated in English after the box)

- Every number says what it counts, on which papers, from which question (the open question or the multiple choice), which model and run, and whether it is a fixed fact of the dataset or a model result; a threshold is explained in words with an example. (2026-10-13: user, "Which question is the 205?")
- Every term (HR2, label, target group, vector, strength, layer, setting, ...) is explained in the same reply the first time it appears, with one example; never rely on an earlier message. (2026-10-13: user, "What does label actually mean", "What is the target group") This includes my own short names: run and config tags, config keys, symbols and column names are never used bare. Wrong: "向量 knr（11185567）已完成" / "tau 候选 0.5、1、2 都太小". Right: "known + notsure + recalled 三组 build 论文的向量（运行名里简写成 knr）已完成" / "wmean 的权重是 exp(margin / tau)，tau 越小，margin 大的论文权重越压倒性". (2026-10-18: user, "向量 knr knk 是啥 为啥多了新的词？", "啥是 tau") Analysis entry numbers too. Wrong: "E6（CPU）名字前状态能不能超过…". Right: "E6，我给诊断实验起的编号（分析清单的第 6 条）：读模型自己答案里每个名字之前的隐藏状态…". (2026-10-21: user, "e6是啥")
- My own housekeeping (rule text, memory notes, what I will record) never goes into a reply about the research: I do it silently and name it in one line at the end. Wrong: a discussion of the method direction ending with a block of proposed code.md lines "要你点头". Right: do the discussion; last line "规则已写进 code.md（存储精度、重复代码、静默回退）". (2026-10-21: user, "我在和你讨论研究方向你在这写 claude rule")
- Explanations are full sentences that say what, why and what follows; never fragments or lists of nouns. (2026-10-13: user, "From now on, say everything in full")
- Every sentence names its subject; every new idea gets a worked example from our data. (2026-10-07, 2026-10-08: user)
- For every proposal: the alternatives considered, why this one, and what it gives up; the user decides only after seeing that. (2026-10-13: user, "You still haven't convinced me")
- No timelines or schedules unless the user asks. (2026-10-13: user)
- When showing what a review or audit changed, give a before/after table of what would have gone wrong, not a list of items. (2026-10-13: user)

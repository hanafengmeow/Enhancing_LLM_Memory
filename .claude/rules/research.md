# Thinking, planning and discussing research (always loaded)

For every proposal, plan, experiment design and answer about the research. Sources at the end.

## Before proposing anything
- Every part of a plan says how it serves the research goal: making a model recall long-tail knowledge it holds but cannot retrieve, tested on paper authorship (it picks the true author list among options but cannot name the authors). Measuring recognition is a tool for choosing papers, never a goal; keep the user's definitions unless the user agrees to change them. (2026-10-13: user, plan v2 drifted) The method is GENERAL (user, 2026-10-21): every part is stated for any fact (subject, relation, answer); authorship is the testbed. Wrong: "prior = the mean state of papers of the same field". Right: "prior = the part shared by all questions of the same relation". (2026-10-21: user, "你又去说领域…你又忘了我们到底想要研究什么问题了")
- Scope is steering only: no plans for, or coordination with, the teammates' directions. (2026-10-13: user)
- State the question it answers, the hypothesis, the result that would refute it, and the decision that result changes; if it changes no decision, drop it or label it time-boxed exploration. (2026-10-13: user; Platt, Popper)
- Keep asking "why" until the answer reaches the project goal (the model names authors it recognises) and the next milestone; say so when a step serves neither. (2026-10-13: user)
- Place every question in the whole experiment first: what it depends on, what depends on it, what changes downstream; never answer only the literal question. (2026-10-13: user)
- For each effect, name at least two rival explanations, always including noise or an artifact (fame, name style, list length, lucky name matches); prefer the experiment whose outcome differs between them. (2026-10-13: Chamberlin, Platt)
- Before borrowing a method from a paper, compare its setting with ours (model, data, labels, metric, prompt, one answer vs a list of names) and say how each difference is handled or tested. (2026-10-13: user; Tan et al. 2024) The same for a theorem: write its conditions and check them against the model before stating any prediction from it; a conclusion stated from memory can be the reverse of the theorem's. Wrong (2026-10-21): "Wiener filtering: amplify the directions with small gain" (the coefficient s/(s^2+tau) goes to 0 with s); "a slow-converging memory has a larger fixed-point residual" (it is (1-lambda)||h-h*||, smaller). Right: "the Wiener coefficient suppresses unreliable directions; this says how to bound a push, not where the fact is".
- Before discussing or planning an experiment, read docs/experiment_design.md and check every fact you use against the runs, splits and results it names; say what is reused, what must be re-run with changed parameters, and why. (2026-10-13: user; 2026-10-18: user) Its "This round" table lists what is decided: never offer a decided item as a new proposal. Wrong (2026-10-18): "known 和 known + notsure 这两轮先别跑" as a new idea, while step 5 already said this round is known + notsure + recalled only. Right: "按设计，这一轮只跑 known + notsure + recalled；新的只是余弦结果，它会影响之后要不要跑另外两个。" (2026-10-18: user, "我们本轮本来就是只跑known + notsure + recalled 不是吗？", "不要一直重复同样的问题")

## When presenting options
- For each option give its purpose, the question it answers, its output, its cost, its main risk and how much that risk could damage the whole experiment; then recommend one, with the reason and a fallback. Never list options without this. (2026-10-13: user)
- Explain each option with a concrete worked example from our data. (2026-10-07: user)

## While designing
- For every design choice (a rule, a threshold, a score, a filter, a normalisation, a shortcut), write next to it: why this way, what research value it adds, and what possibly valuable information it discards; keep information (report it) rather than filter it unless the cost is real. (2026-10-13: user)
- Write the decision tree before running: for each plausible outcome (works, null, harmful), the next step and which outputs of this run it uses. (2026-10-13: user, "think ten steps ahead"; Platt, Klein)
- Every steering comparison has no steering, a prompting baseline, and a null from many random directions of matched norm, plus a label-shuffled vector when the vector comes from labels. (2026-10-13: Adebayo et al. 2018; AxBench)
- Measure the target behaviour (true authors named in free generation), not only a proxy (MC accuracy, log p), and say how the two could diverge. (2026-10-13: Pres et al. 2024; Nanda 2025)
- Run a pre-mortem: assume the result came back useless, list the likeliest reasons, change the design to prevent them. (2026-10-13: Klein 2007)
- Say what each stage outputs, where it is written, which later stage reads it, and what can run in parallel. (2026-10-13: user)

## Before running
- Fix the selection rule (vector, layer, strength, position, metric) and the success threshold before seeing results; select on tune, confirm once on test. (2026-10-13: Nosek et al. 2018; Gelman & Loken 2013) This governs the confirmatory step only (a chosen setting sent to test). An exploratory read (a diagnostic, a first look at a signal) gets no thresholds: lay out the distributions per bin and per group, read per paper, and let the shape decide the next design. Wrong (2026-10-22): "four criteria, all must pass, >= 15%" for the first reverse-scoring look (user: "探索性实验不能被这些限制"). Right: "plot the rank distributions forward vs reverse per bin and group; list the papers that flip; then design".
- Estimate the smallest effect the data can detect (sizes, label noise); if the expected effect is smaller, enlarge the data or do not run. (2026-10-13: Card et al. 2020)
- Check feasibility (GPU memory, time per item x items, queue, storage: home 75 GB, the course folder deleted when the course closes) and run the smallest version that answers the question; smoke-test that strength 0 reproduces the unsteered output and that outputs parse. (2026-10-13: Karpathy 2019; Dodge et al. 2019)

## After results
- Read raw outputs and per-paper effects before averages; report the spread and the share of papers that move the wrong way. (2026-10-13: Karpathy 2019; Tan et al. 2024)
- Report effects with uncertainty (paired bootstrap, rank within the random null) and the number of settings tried; the best cell of a grid is exploratory until confirmed on test. (2026-10-13: Henderson et al. 2018; Pineau et al. 2021)
- Before claiming a positive result, try to break it: random directions, shuffled labels, other layers, and "the model just names more people". (2026-10-13: Lipton & Steinhardt 2018)
- After each result, write what it ruled out, what it changes in the plan, and the next step or stop. (2026-10-13: Platt 1964)

## When answering
- Label each claim as verified (ran or read it, with path or citation), inferred, or recalled from a paper; say "unknown" rather than guess. (2026-10-13: Lipton & Steinhardt 2018) A comparison is verified only when both sides were read; what another person's slide or doc says is "their claim", and what it does not say is "not stated". Wrong (2026-10-27, teammate's slides): "his prompt is ours, I checked config/prompts/open_question.json" (only our file was read); "a 1,023-paper subset" (the slide never says which). Right: "his slide says it uses the prior work's prompt with title and year; ours is that prompt too; his text is not shown, so not verified"; "1,023 papers: the slide does not say how they were chosen". (2026-10-27: user, "他都没 repo 你怎么知道和我们一样？", "哪里的子集") The same for a reason given against an option (a rule, a past incident, a tool's limits): read the rule's text, the incident's note and the tool's docs before sending it, and recommend "write our own" over an existing tool only after reading that tool's docs. Wrong (2026-11-11): three replies, three reasons against HyperQueue: "its server on the login node is what RC warned about" (the warning was conda run by ~/.bashrc on every ssh), "it may only go into the course folder" (cluster.md forbids pip packages in ~/.local, nothing else), "our own worker queue is better" (its docs were unread; it has queues per partition, priorities, time requests and restarts). Right: read cluster.md, the memory note and the docs first; then one answer. (2026-11-12: user, "你为什么总是前后说辞不一致", "你确定我们自己写会比 HyperQueue 更好")

## Sources
Platt 1964 "Strong Inference" (Science 146:347); Chamberlin 1890 "Multiple working hypotheses"; Popper (Stanford
Encyclopedia of Philosophy); Nosek et al. 2018 PNAS (preregistration); Gelman & Loken 2013 "Garden of forking
paths"; Klein 2007 HBR (pre-mortem); Hamming 1986 "You and Your Research"; Schulman 2020 "An Opinionated Guide to
ML Research"; Lipton & Steinhardt 2018 (arXiv:1807.03341); Henderson et al. 2018 (1709.06560); Dodge et al. 2019
(1909.03004); Pineau et al. 2021 (2003.12206); Card et al. 2020 (2010.06595); Karpathy 2019 "A Recipe for Training
Neural Networks"; Nanda 2025 (research-process posts; "A Pragmatic Vision for Interpretability"); Adebayo et al.
2018 (1810.03292); Makelov et al. 2024 (2311.17030); Tan et al. 2024 (2407.12404); Braun et al. 2025 (2505.22637);
Wu et al. 2025 AxBench (2501.17148); Pres et al. 2024 (2410.17245).

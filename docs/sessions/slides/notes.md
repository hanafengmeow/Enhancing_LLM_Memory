# slides: standing instructions (the guide for every deck)

This session makes every slide deck of the project from 2026-11-30 on (user, via the coordinator: "以后都要用这个
session 来做 slide"). It computes no results: each figure is drawn by the session that owns the results, to the
standard in section 3. Each line: the rule, then (source, date). "User" = Hana's own words; where they reached me
through another session, that session is named. Section 7 lists the conflicts between sources and how each was
settled; the newest user statement wins.

Sources collected on 2026-11-30: .claude/rules/figures.md, communication.md, research.md; the meeting-report skill;
memory notes feedback-slide-figures and feedback-report-follow-outline; docs/decisions.md; the notes and tracks of
results, doc-slides, gen-select, bipo, paper, results-compare, coordinator; the user's own messages in the
transcripts of the sessions that made decks (doc-slides/main 68fc9ed7 and c133bf88, MLflow 479f419b, results
dfbcec4a, gen-select 9f90a21f, bipo 230bd81d, coordinator 35a6318f); the 10/26 template
(ELM_TrainningData/slides_2026-10-26/tpl_helpers.py, style.py) and gen-select's 11-16 deck scripts (side-session
notes folder of local_c7474e71, gen-select_scratch_scripts/gslides/).

## 1. Scope and process
- Every slide deck of the project is made here; no other session makes slides (user, 2026-11-30).
- Do not make a deck until the user asks for one (coordinator's brief, 2026-11-30).
- No result is computed here: no GPU, no paid API, no run folder, no CPU analysis. Numbers are read from run files;
  anything that needs computing goes to the owning session (section 6) (user, 2026-11-30).
- Plan first, then one page, then the rest: (1) a ledger of what is new since the last deck (meeting-report skill
  sections 1-3: last deck and doc tab as the boundary, HANDOFF.md, design docs, observations/, the sessions' tracks);
  (2) a headings-only framework, one line per slide saying what it tells the audience, shown to the user in Chinese;
  (3) after her yes, the first slide alone ("你先写第一页我看看", gen-select, 2026-11-16); (4) the rest, then the
  review below (meeting-report skill sections 4-6; doc-slides notes, 2026-10-15/22).
- Follow the user's outline when she gives one: her steps become the slides, each said in full sentences with the one
  or two numbers and one example that carry it; neither a data dump nor a few bullets (memory
  feedback-report-follow-outline, 2026-11-13).
- Before a deck is shown as finished: three read-only reviewers in parallel (logic and order; concision vs
  completeness; duplication and numbers against their files), fixes, again until no high or medium finding or after 3
  rounds (meeting-report skill section 6, 2026-10-22).
- The team deck holds other people's slides: never edit them; insert ours where the user says; slides the user deleted
  stay deleted ("我删的不要了", gen-select, 2026-11-16).
- Replies to the user in Chinese, once, plain, every term explained with an example (communication.md); repo docs in
  English (memory feedback-repo-english-git-rules).
- Register and keep this session's row in SESSIONS.md; keep track.md current (working.md, 2026-10-22).
- Commit only this session's own paths, author Hana Feng, no Co-Authored-By trailer; rebase on origin/main and
  `git push origin HEAD:main` (working.md, 2026-10-13/28). Deck sources (pptx builders, figures) are not committed to
  the repo; they live outside git (ELM_TrainningData/, per deck) unless the user decides otherwise.

## 2. Deck structure and wording
The advisor's guidance (CS 7980 lecture "6. Present a Paper", read 2026-10-26; meeting-report skill section 0):
- 60-120 s per slide; few words, visuals over text; never read the slide.
- Open with the problem (a hook: an example or a question) before the method; order: problem, background, method,
  results against the strongest baseline, conclusions; lead with the key finding; at most three takeaways.
- Define every acronym; backup slides for the questions you expect.
- Check before showing: nothing unnecessary; clear to a mixed audience; results explained with their impact; why the
  work matters; the takeaways stated.

The user's rules:
- Few words on a slide, or the audience reads instead of listening (doc-slides/main session, 2026-10-05); a page with
  too much text for a meeting is cut or turned into a picture ("文字有点太多了 … Infograph", gen-select, 2026-11-13).
- A comparison is drawn as a figure where it can be ("对比这页不能画成图吗？", bipo, 2026-11-16).
- New content goes on new slides, never crammed into one ("用新的标签页写 不要全部写到同一页", bipo, 2026-11-16).
- A results slide stays simple: the metric, and where it helps and where it harms by citation bin ("简单一点 不要有复杂的
  数据 说清楚 recall 还有 citationbin 的提升和伤害", bipo, 2026-11-16).
- Story order: the evidence for a choice comes before the chosen setting (the full layer-by-strength curve before the
  layer-24 analysis: "这是我们选择 24 层的原因"); the test result right after the tune result, with a tune-vs-test
  statistics table (results, 2026-10-26).
- An experiments slide: what we ran → results → what it implies, each method (ITI, BiPO, ...) explained in one line;
  a next-steps slide: what we found → the improvements that follow → the literature (paper names, method, result)
  (results, 2026-10-26).
- The user's outline says what a slide must convey, not its words: the wording follows the earlier decks (the same
  plain phrases, e.g. "A steering vector is a fixed set of numbers added inside the model while it answers. CAA
  computes it as an average difference; BiPO trains it."), short and easy for a newcomer, with no extra notes, asides
  or jargon ("elicitation families", "verify the shelf", "inference time", "greedy decoding"). Wrong (Update 3 slide 3,
  2026-11-30): the outline's English pasted as is. Right: "Step 1 · Check: Does the model hold the authors at all?"
  (user, 2026-11-30: "记住我给你的框架只是告诉你这页我想说什么 措辞你要保持以前的 并且简单易懂 不要有太多不必要的注释和废话").
- Tone and repetition (user, 2026-11-30, Update 3 slide 4): present our own checks neutrally, as validation, never as
  criticism of the prior work (no "prior work's ... overstated"); no teammate's name in a method's name; no spoken
  transition line on a slide ("Handoff to Zhiqi"); a fact is stated once in a deck: the model (Qwen3-32B) is named on
  the background slide only, and later slides say "the model" ("这个论调不对", "不需要反复强调 qwen32b 所有的页都不要重复").
- A comparison of a few numbers across conditions is a grouped bar chart with the values on the bars, not a table plus
  cards repeating it (user, 2026-11-30: slide 4, "上下内容完全重复，字太多"); bars drawn as shapes in the template are fine
  for numbers read from a file, with the file named in the builder.
- Labels in plain spoken English, never our analysis code names: groups as "MC-Known, Open-Missed" and "Unknown in
  Both", not "Target / Control" (which also clashes with a control experiment); "fake title", not "fictitious title";
  no stacks of bracketed intervals on a chart: one key number per bar, the interval once in a footnote (user,
  2026-11-30, Update 3 slide 5: "太绕、太像实验笔记", "fictitious 这个词也不好懂换个最简单的词").
- Metrics are defined briefly, in a small part of the slide, without a worked example; no setup box (model, decoding)
  unless asked; a background slide states the prior work's conclusion, not only its numbers (user, 2026-11-30, Update 3
  slide 2: "这个指标不需要举例 只用少半面清晰的写出来", "model setup 不要", "这页没写前作的结论").
- Plain words, never our shorthand: "N papers newly name a true author" and "N no longer name any", not "rescued" /
  "lost"; no "advisor's idea" labels; every term defined on the slide where it is used (results, 2026-10-26, said
  twice). This covers run tags, setting ids, column names and our analysis numbers (E6 etc.): a title says the
  question, e.g. "In the model's own answers, can we tell before a name is written whether it will be true or made
  up?" (results, 2026-10-26).
- No speaker notes; the "Presenter Hana Feng" pill of the template stays (results, 2026-10-26).
- In example tables, the names that count as right are highlighted with a fill (results, 2026-10-26).
- The prior work is "Dreaming Up Authors", never "Zhong et al." (doc-slides/main session, 2026-10-05; results and
  figures.md, 2026-10-26).
- Claims no stronger than the statistics: the CAA test is within noise, so no slide presents a positive steering
  result (paper notes, coordinator, 2026-10-30); an interpretation is stated in its weakest form, with its papers and
  setting (research.md, 2026-11-18).

## 3. The figure standard (one standard; the owner draws to it)
Base: .claude/rules/figures.md (advisor's lectures "5. Write a Paper" and "6. Present a Paper" and colorbrewer2.org,
2026-10-26), with the user's later corrections; where they differ, the correction is written here (section 7).

Shape and size
- One panel per image; never several panels squeezed into one figure ("你不要一次画两个图 一张一张的画 … 太挤了",
  gen-select, 2026-11-16; bipo notes, 2026-11-16). Two views go side by side as two images on the slide.
- Wide, never square ("为什么每个图都是方的？？？ 看起来好拥挤", gen-select, 2026-11-05): drawn at the size it is
  shown, about 7.6 x 4.0 in for a full-width figure (gen-select's 11-16 figures; plots.py SLIDE_WIDTH 9.4 in is the
  most a slide can take), 300 dpi, sharp ("你的图像素都好差", bipo, 2026-11-16).
- Figures fill the space they get; the slide's own text may be smaller (results, 2026-10-26).

Look (the Nov 5 meeting doc's figures are the reference; memory feedback-slide-figures, 2026-11-16)
- Thin lines and small markers: line width about 1.1, marker size about 3.5, error bars 0.7 wide with caps of 2
  ("weight 有点重 导致看起来很不清爽", gen-select, 2026-11-16).
- Boxed axes (all four sides), legend inside the axes without a frame; no "promo" look (bold lines, coloured end
  labels, no frame) (memory, 2026-11-16).
- Series that would overlap are shifted sideways so every error bar shows (results, 2026-10-26: "我喜欢第一版 每个颜色的
  线单独有自己的"; gen-select's 11-16 figures: offsets of 0.1 per series).
- The y range is chosen so the lines separate ("纵坐标的区间要变小一点 把每条线的区别分开", MLflow session,
  2026-10-19); no log axis unless the user asks ("为什么 … 纵坐标是 10 的 0 次方和负一次方？", gen-select, 2026-11-05).
- Citation bins: the 13 bins on the x axis, with grey background bands (#f2f2f2) and the labels cold (0-32), mid
  (33-512), hot (513+) (memory, 2026-11-16; gen-select's fig_recall_bins.py).
- A dense chart (many series, e.g. 16 layers × 4 vectors) gets small ticks and legend (8–9 pt) and hair-thin lines
  (about 0.7, markers 2–3) so the plot area dominates (user, 2026-11-30: "扫描图字体太大了 有点挤占图的大小 线条有点太粗了").
- Results of a method across metrics go in a table (rows: true authors per 100 papers, H, Coverage, HR2, Recall, each
  with its formula; columns: tune, test), not bullet points; no summary banner under a result slide that only
  repeats it (user, 2026-11-30, CAA slide).
- Method slides' figures show extra true authors named per 100 MC-Known papers against the method's own baseline,
  except where made-up names move a lot: gen-select's figure shows the change in Coverage and in H together (user,
  2026-11-30: "gen select要有 coverage+h 的图"). When Recall and Coverage disagree, the slide says why in words (BiPO
  test: Recall +0.49 from fewer made-up names, Coverage +0.05; user: "这个数据的结论也要写进去"). Every table keeps
  the prior work's HR2 and Recall rows, so each method can be read in the prior work's measure.
- A method slide shows how the method works as a small diagram in the template (steps, chips, arrows), not only its
  result chart; a chart that repeats numbers already on the slide is dropped (user, 2026-11-30, CAA slide).
- Fonts at least 11 pt at the size shown (figures.md, 2026-10-26); gen-select's 11-16 figures: 11 pt body, 12 pt
  title, 10.5 pt ticks and legend, DejaVu Sans (figures stay in DejaVu Sans: C10).

Colour (ColorBrewer by the nature of the data, figures.md; hues purple, orange, pink, user: "图我不喜欢绿色系 我喜欢紫色
橙色 粉色系列", gen-select, 2026-11-16)
- Sequential (ordered low to high: strength, number of samples, temperature, layer): Oranges (#fdae6b, #e6550d,
  #a63603), RdPu (#fa9fb5, #f768a1, #c51b8a, #7a0177) or Purples; light = low, dark = high; the lightest class never
  as a line on white.
- Diverging (centred on 0: change after minus before): PuOr, the middle class at 0 (my mapping of figures.md's RdBu
  to the user's hues; section 7, C2).
- Qualitative (categories): Dark2's purple #7570b3, orange #d95f02, pink #e7298a (a fourth: Dark2 brown #a6761d), each
  with its own marker so colour is never the only cue.
- Never green, never yellow (user, 2026-11-16; advisor, figures.md). The greedy / unpushed baseline: black dashed
  #252525 with square markers; controls and random directions grey #737373, their band #d9d9d9 (figures.md; plots.py).
- One line style means one thing in a deck: dashed is the baseline only ("这个虚线和虚线 … confused", bipo, 2026-11-16).
  Every colour and shade is explained in the legend or on the slide ("蓝色 浅色 灰色 啥意思？", gen-select, 2026-11-16).

Words and statistics
- The metric is named on the axis and defined in words above the figure or on the slide (gen-select, 2026-11-16: "直接
  叫 recall 在图的上面写清楚 recall 什么意思"); names as in section 4. Axes in words with the unit, never a setting id
  or a column name (figures.md, 2026-10-26).
- A statistic is named as computed ("mean of 100 answers", "best of 10 answers"), never a loose label ("不要叫 one
  sampled answer 你怎么算的就叫什么", gen-select, 2026-11-05); a value picked with the answer key is marked so
  (gen-select's 11-16 legend: "* picked with the answer key").
- Uncertainty is shown. When a method is compared with its baseline on the same papers, the figure and its table show
  the per-paper change (after minus before on the same papers) with its 95% interval, author-block bootstrap where the
  run has it, not each mean with its own interval ("第六页的图和表都换成配对差", gen-select, 2026-11-25, after the
  advisor's question about overlapping intervals; results-compare notes, 2026-11-25). Controls appear as a grey band
  or grey points next to the tested setting (figures.md; research.md).
- Push strength as a multiple of the natural norm, the share of the hidden-state norm in words on the slide; never
  "early layers do not work" (figures.md, 2026-10-26).
- On the slide, a context line under the title says what is plotted, on which papers, from which run, and the title or
  the banner says what to conclude (figures.md, 2026-10-26; the 11-16 template's context line).
- No local file paths, debug text or duplicated titles (figures.md, 2026-10-26).

## 4. Names of metrics and groups
- 1 − HR2 = M/(M+U+H) is **Recall** (higher is better), the prior work's "recall accuracy"; M/(M+U) is **Coverage**,
  the share of the true authors named (docs/decisions.md; user, 2026-11-30: "既然我们用了 coverage，就把 jaccard 还原成 recall 吧
  和前作一致", after naming it Jaccard earlier that day). M = true authors named, H = made-up names, U = true authors not
  named. Coverage is never shown without H (a method that writes more names raises both).
- HR2 itself, where shown, is the prior work's (H + U) / (M + H + U) (results notes and experiment_design.md,
  2026-10-26), and the result pages show the prior work's measure, since the advisor knows it (results, 2026-10-26:
  "他的前作主要指标是 hr2").
- When Recall rises, the slide also shows Coverage and H, so a gain from fewer made-up names is not read as authors
  recovered (decisions.md 2026-11-18: BiPO's L24 test, Recall +0.49 points, Coverage +0.05 [-0.46, +0.61]).
- Groups as renamed on 2026-10-18 (decisions.md): recalled, known, notsure, unknown, each defined on the slide in
  words ("known: cannot name the authors but picks the true list in 3 or 4 of 4 multiple-choice orders").
- Methods by name, versions by method: CAA (version 3), BiPO, gen-select (sample then choose), starts_choice (forced
  first tokens) (memory project-versions-by-method); never a bare analysis number.

## 5. Numbers: where each comes from and how it is checked
- Every number on a slide is read from a run file (summary.csv, tests.csv, observations/ entries traced to their run),
  never from memory or from an earlier deck, and read again before it is typed (communication.md; doc-slides notes,
  2026-10-15; meeting-report skill section 6). The ledger (scratchpad) records for each: the file, the papers, the
  question (open question or multiple choice), the model and run, and whether it is a dataset fact or a model result.
- Each number on a slide says what it counts and on which papers (communication.md, 2026-10-13).
- A number not in any run file is asked of the owning session (section 6), never computed here.
- Before a deck is final, a read-only check traces every number to its file and every claim to its statistics (the
  checks of the paper-check skill, applied to the slides' text); report text for Overleaf goes through paper-check
  itself (CLAUDE.md skills list).

## 6. Figures: who draws them, and how they are asked for
- This session never draws a result figure of a project session's results. Exception (user, 2026-11-30): a teammate's
  results (Zhiqi, Minyan), which no session here owns, are drawn here from their own files when the user asks, with the
  file named in the script.
- (For our own results:) this session never draws a result figure. It asks the session that owns the results, naming: the slide and what the
  figure must show; the exact data (run path, file, columns, papers, settings); the form (axes, series, bins, the
  statistic and its interval); and this guide's section 3 plus .claude/rules/figures.md as the standard. The owner
  returns the PNG (and its script's path). A figure that breaks the standard goes back to its owner with the rule it
  breaks (user, 2026-11-30).
- The request goes straight to the owner with SendMessage to its session id (user, 2026-11-30); when unsure who owns
  it, ask the coordinator local_c7474e71-335b-41a5-80cd-c76b878125ac.
- Reuse a figure from an earlier deck when it meets the current standard; otherwise redraw it from the same run
  files (user, 2026-11-30: "可以复用的图也直接复用就好 不能复用就重新画").
- Diagrams that hold no data (a pipeline, a method sketch) and tables of numbers read from run files are made here, in
  the template.

| Results | Owner session | Id |
|---|---|---|
| CAA (version 3, caa2) | caa-next | local_0d29b0be-8b27-4407-915e-378489604c75 |
| BiPO | bipo | local_0a44d751-0a8e-4024-9fca-cb8be6d18436 |
| gen-select | gen-select | local_57de8549-0b24-4c80-8b46-bcc7d957356e |
| starts_choice, method-v4, experimental/ studies | new-method | local_ff2d36aa-2f27-4207-9bbf-2ca43d952359 |
| comparisons across methods | results-compare | local_462bc5c9-3076-4c54-abd3-9c93a730afae |
| the raw dataset (Tamir's) | raw-data | local_a8f7db0d-433b-4dc8-a166-d7d359ddeafe |
| unsure | coordinator | local_c7474e71-335b-41a5-80cd-c76b878125ac |

## 7. Conflicts settled on 2026-11-30 (the newest user statement wins; every row confirmed by the user on 2026-11-30)

| # | Topic | Older source | Newer source | Rule now |
|---|---|---|---|---|
| C1 | what "recall" means on slides | slides: recall = 1 − HR2 (gen-select, user 2026-11-16: "recall 不是 1-hr2 吗？"; memory feedback-slide-figures; bipo notes 2026-11-16); the coordinator told results on 11-18 that slides were not re-decided | paper: Jaccard = 1 − HR2, recall = M/(M+U) only (user 2026-11-18, decisions.md); results-compare uses it (2026-11-25) | Jaccard on slides too (user, 2026-11-30: "可以"); M/(M+U) renamed Coverage the same day (user: "同意"); then 1 − HR2 back to Recall, as in the prior work (user, 2026-11-30: "就把 jaccard 还原成 recall 吧") |
| C2 | colours | figures.md and plots.py (2026-10-26): sequential BuGn, Dark2 with green first, diverging RdBu; the 10/26 deck's vector in green | user 2026-11-16: no green; purple, orange, pink | ColorBrewer kept; Oranges / RdPu / Purples, PuOr, Dark2 purple-orange-pink (section 3) |
| C3 | speaker notes | figures.md (2026-10-26): a speaker note says what is plotted | user (results, 2026-10-26): no speaker notes | none; the context line on the slide says it |
| C4 | axes, size, dpi | 10/26 style.py: top and right spines removed, font 13, 200 dpi | user 2026-11-16 (memory): boxed axes, thin lines, 7.6 x 4 in, 300 dpi | 11-16 look |
| C5 | axis wording | figures.md (2026-10-26): "extra true authors per 100 known papers" | user 2026-11-16: "不要写什么 true authors names … 直接叫 recall 在图的上面写清楚" | the metric's name on the axis, its definition above the figure |
| C6 | error bars | figures.md (2026-10-26) and gen-select's 11-16 figures: each mean with its 95% interval | user 2026-11-25: per-paper paired change ("配对差") | the paired change and its interval when comparing on the same papers |
| C7 | who draws figures, how sessions talk | results notes (2026-10-26) and paper notes (2026-10-30): results-present draws all figures; coordinator notes (2026-10-28): sessions never message each other | user 2026-11-30: the owner of the results draws; this session asks it directly | section 6 |
| C8 | template version | 10/26 tpl_helpers.py layout (title at 0.56 in, section label 9 pt) | gen-select's 11-16 adapter pp.py (section 10 pt, title 20-22 pt at 0.38 in, context line, banner 12 pt), built on the same helpers after "严格按照以前的风格" | the 11-16 adapter |
| C9 | bringing slides into Google Slides | memory (2026-11-16): clipboard copy-paste between decks failed in the built-in browser | bipo (2026-11-16): copy-paste works in Claude in Chrome with "Keep original styles" | everything in Claude in Chrome, where the user is signed in (user, 2026-11-30: "不能直接在 chorme 里操作吗？"): File > Import slides there, copy-paste with "Keep original styles" as fallback |
| C10 | font family | figures.md: one font family across a deck | both approved decks: slides in Noto Sans KR, figures in DejaVu Sans (Noto Sans KR is not installed on the laptop) | kept as in the approved decks: slides Noto Sans KR, figures DejaVu Sans (user, 2026-11-30: "用这个") |

## 8. Building a deck and bringing it into Google Slides
- Template: the 10/26 deck's python-pptx helpers, ELM_TrainningData/slides_2026-10-26/tpl_helpers.py (outside git),
  through gen-select's 11-16 adapter pp.py (side-session notes folder of local_c7474e71,
  gen-select_scratch_scripts/gslides/pp.py; class Page: header, context, banner, table, picture). Follow it strictly
  (memory, 2026-11-16; "要严格按照以前的风格来写", gen-select, 2026-11-16; "你不要改变字体和配色风格",
  doc-slides/main session, 2026-10-05).
- What the template fixes: 10 x 5.625 in slides; Noto Sans KR; colours ink #191919, body #555555, muted #8A8A8A,
  indigo #3442C8, violet #5B6CFF, fills lav #EEF0FF, lav2 #D3D8FA, lav3 #C9CEF5, peach #FFF1ED, gray #F3F4F6; top left
  the slide number and section in violet bold; top right the pill "Presenter Hana Feng"; the title bold 16 pt ink, its
  box at x 0.40 in, y 0.51 in, 9.2 in wide, below the presenter pill (the user's own edit of the Update 3 deck,
  2026-11-30: "标题的字号我改小了 整行也往下移了 以后以我的为标准"); a muted 10 pt context line at y 0.86 in; the conclusion in a lavender banner with a violet bar at the bottom; footer "CS 7980 ·
  Enhancing Memory of LLMs" and the page number in 7 pt muted. Green fills of the template (mint, green) are not used
  for new slides (C2).
- Build: a .pptx with python-pptx (/opt/homebrew/Caskroom/mambaforge/base/bin/python3 has it), figures embedded with
  add_picture at their aspect ratio (memory, 2026-11-16). The user wants a slide, never a PNG alone ("你没给我 slide
  本身吗？？我要的不是 Png", MLflow session, 2026-10-19).
- Upload: the Google Drive connector's create_file with contentMimeType
  application/vnd.openxmlformats-officedocument.presentationml.presentation and base64Content as a file reference;
  Drive converts it into a private Google Slides file (bipo, 2026-11-16).
- Into the team deck, in Claude in Chrome (the user's Chrome, signed in; user, 2026-11-30): File > Import slides
  (gen-select, 2026-11-16, then in the built-in browser); fallback: select the slides in the uploaded file, cmd+C,
  cmd+V into the team deck, "Keep original styles" (bipo, 2026-11-16). A single
  image into an existing slide: createImage with the contentUrl of that image in the uploaded temporary presentation
  (memory, 2026-11-16). The user does not drag images in herself ("为什么我要自己拖", gen-select, 2026-11-16).
- Check every imported slide by thumbnail or screenshot. The user's Drive keeps only the deck itself: each temporary
  upload is moved to the Drive trash as soon as its slides are imported (user, 2026-11-30: "为什么你留下了各种版本？
  能不能只有一个清爽的 update3"); the deck is named after the talk ("Update 3").

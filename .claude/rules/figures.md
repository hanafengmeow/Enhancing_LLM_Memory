---
paths:
  - "src/elm/**/figures.py"
  - "src/elm/common/plots.py"
  - "scripts/figures.py"
---
# Drawing figures (for runs, docs and slides)

From the advisor's lectures (CS 7980 "5. Write a Paper", "6. Present a Paper", 2026-10) and colorbrewer2.org; the
hex codes live once, in src/elm/common/plots.py (PALETTES). Figures for a run are drawn by the stage's figures.py
(structure.md); figures made only for a deck follow the same rules.
Figures for a slide also follow the slide standard in docs/sessions/slides/notes.md section 3; the slides session makes
every deck and asks the session that owns the results to draw each figure (2026-11-30: user).

## Colour (colorbrewer2.org; advisor: "don't pick colors randomly", "yellow does not display well on screen")
- Pick the scheme by the nature of the data (2026-10-26: advisor's lectures):
  - sequential (ordered low to high: strength 1x-16x, layer, citation bin as a scale): light = low, dark = high,
    e.g. Oranges, RdPu or Purples; its lightest class is a fill only, never a line or marker on white.
  - diverging (centred on a meaningful middle: effect minus controls around 0): PuOr, the middle class at 0.
  - qualitative (categories without order: the 4 aggregations, the groups, vector vs control): Dark2's purple, orange and
    pink (a fourth: Dark2 brown), plus a distinct marker per series so colour is never the only cue.
- No green and no yellow series (2026-11-16: user, "I do not like greens in figures; I like purples, oranges and pinks"); src/elm/common/plots.py
  still holds the 10-26 schemes, which only the stages' run figures use.
- Controls and baselines in grey (#737373, band #d9d9d9); the thing being tested in a colour.

## Every figure
- A caption (doc) or, on a slide, a context line under the title (no speaker notes: 2026-10-26, user) that says what is plotted, on which papers, from which run, and what the
  reader should conclude; on a slide the conclusion is the title or the banner (2026-10-26: advisor, "give each
  figure a caption ... meaningful").
- Axes labelled in words with the unit ("extra true authors per 100 known papers"), never a setting id or a column
  name; terms and acronyms defined on the slide or in the caption (2026-10-26: advisor, "avoid acronyms").
- Readable fonts: at least 11 pt at the size the figure is shown; one font family across a deck (2026-10-26: advisor).
- Uncertainty shown: 95% intervals as error bars, the controls as a band or points next to the tested setting
  (2026-10-26: advisor, "provide statistical significance/error bar"; research.md).
- Push strength written plainly as a multiple of the natural norm; the share of the hidden-state norm goes in the
  caption, and no caption claims that early layers "do not work" (2026-10-26: user, via the main session).
- The prior work is named by its title, "Dreaming Up Authors", never "Zhong et al." (2026-10-26: user).
- One panel per image, wide (about 7.6 x 4 in), 300 dpi, thin lines and small markers, boxed axes (2026-11-16: user).
- Comparing with a baseline on the same papers: plot the per-paper change and its 95% interval, not each mean's own
  interval (2026-11-25: user, "paired difference").
- Metric names: Recall = 1 - HR2 (the prior work's "recall accuracy") and Coverage = M/(M+U), shown with H
  (docs/decisions.md, 2026-11-30: user); the axis names the metric, its definition is written above the figure (2026-11-16: user).
- Series that would overlap are shifted sideways so every error bar shows; one line style means one thing (dashed =
  the baseline only) (2026-10-26, 2026-11-16: user).
- No local file paths, debug text or duplicated titles on a slide (2026-10-26: the 10/19 deck showed a file:/// path).

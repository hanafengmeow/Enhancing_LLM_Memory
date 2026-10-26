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

## Colour (colorbrewer2.org; advisor: "don't pick colors randomly", "yellow does not display well on screen")
- Pick the scheme by the nature of the data (2026-10-26: advisor's lectures):
  - sequential (ordered low to high: strength 1x-16x, layer, citation bin as a scale): light = low, dark = high,
    e.g. BuGn; its lightest class is a fill only, never a line or marker on white.
  - diverging (centred on a meaningful middle: effect minus controls around 0): RdBu, the middle class at 0.
  - qualitative (categories without order: the 4 aggregations, the groups, vector vs control): Dark2 (or Paired
    when 4 classes must be colourblind-safe), plus a distinct marker per series so colour is never the only cue.
- No yellow series. Controls and baselines in grey (#737373, band #d9d9d9); the thing being tested in a colour.

## Every figure
- A caption (doc) or speaker note (slide) that says what is plotted, on which papers, from which run, and what the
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
- No local file paths, debug text or duplicated titles on a slide (2026-10-26: the 10/19 deck showed a file:/// path).

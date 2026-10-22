# CAA plan v2: split, speed test, measure stage, label stage

**Withdrawn (2026-10-13):** replaced by [plan_v3.md](plan_v3.md) (proposed). Kept until plan v3 is approved, then archived.

**Status: Proposed (assistant, 2026-10-13), not decided.** Overview, terms and decisions: [plan_v2.md](plan_v2.md).

## 1. Split v2 (CPU, made before any label)

Why before labels: the recognition rule is the least certain part of the plan. If the split depends on labels,
every fix of the rule breaks a frozen split. A split of all papers, made first, lets the labels change on CPU.

| Part | Share of each bin | Role |
|---|---|---|
| dev, fold 1 | 15% | build vectors |
| dev, fold 2 | 15% | build vectors |
| dev, fold 3 | 15% | tune-select: the vectors checks and the screen use it |
| dev, fold 4 | 15% | tune-confirm: nothing is computed on it until the primary setting is written down; Update 1 numbers |
| test | 40% | used once, at the end |

- **Author blocks.** Papers that share an author stay in the same part. The key is the exact normalised full name.
  Surname + first initial would chain 3,043 papers (33.4%) into one block, mostly through common East Asian names;
  full names give a largest block of 228 papers (2.5%) (both verified 2026-10-13).
- **Leakage row.** At test, results are also reported without the test papers that share a surname + initial with
  any build paper.
- **v1 papers.** The 472 build and 94 tune papers of split v1 go into dev: the 10/8 runs looked at them.
- **Groups are not in the split.** Target, multiple choice only, unknown and guard come from the label run and apply
  inside each part.
- **Sizes (expected):** dev about 5,465 papers, test about 3,643; each fold about 1,366.
- **Outputs:** data/splits/v2/split.csv (paper_id, citation_bin, field, block_id, part, fold); card.json (seed,
  fractions, block rule, sizes, a balance table per bin and part: papers, fields, authors per paper, year; the
  largest block; the leakage share); README.md. Frozen once a run uses it.
- **Risk:** blocks make fractions uneven in small bins (4,097+ has 122 papers). Damage: low; card.json reports it.

## 2. Speed test (GPU, about 30 minutes, needs the user's yes)

Measures: tokens per second for multiple-choice letter probabilities, greedy generation and teacher-forced scoring
at batch 1, 8 and 32; device_map "cuda" vs "auto"; GPU memory; and on 50 papers whether batched results equal
unbatched ones (same greedy answers, letter probabilities and log p within a small tolerance).
Decides: batch sizes; 19 or 9 likelihood candidates; every 4th layer or 8 layers in the screen.
Code: scripts/cluster/bench_model.py (exists, extended). Results: a speed table in docs/cluster_explorer.md.

## 3. Measure stage (all 9,108 papers, local weights, no steering)

Why: every later stage needs labels, own answers and probabilities from the same model setup that is steered.
Only 11% of OpenRouter answers matched a local run word for word, and 9 of 100 papers changed group in the cluster
trial of 10/8, the only cluster run of Step 1 so far (100 papers). The measure stage is the one expensive step, so
it collects everything later stages may need, once.

Two direct answers:
- **Is the old option construction thrown away?** Partly. The 4-option format stays, and random same-field lists
  stay as a comparison arm on a sample. For the labels, real teams replace random lists, a similar title replaces
  "title hidden" as the main control, one-swap items are dropped, and multiple choice no longer decides the target
  alone: the likelihood test does.
- **Is the likelihood test there to remove the title's influence?** No. The similar-title and post-cutoff nulls
  remove the topic's influence. The likelihood test measures the title's paper-specific effect in the writing
  direction (title to name), the direction steering pushes, without options or letters to guess from.

### 3.1 Pieces

| Piece | How | Question it answers | Kept or new | Main risk | Damage to the whole |
|---|---|---|---|---|---|
| Open answer | old team's prompt, greedy, at most 96 tokens; finish reason and token count saved | recall (M, H, U, FA@1); the baseline; material for C3 | kept, now on local weights | preambles and refusals scored as names | low: robust parser (metrics 5) |
| Record-style answer | "Title: ... Year: ... Authors:", greedy, initials allowed | the cheapest prompting baseline; "recallable with a better cue" | new | -- | none |
| Multiple choice, real teams | 4 options, 4 orders, letter probabilities (one forward pass, no generation), under 4 titles: real, similar 1, similar 2, random | recognition (real vs similar); ceiling; topic knowledge (similar vs random) | new | topic fit that similar titles cannot remove | medium at low bins: the post-cutoff titles calibrate it |
| Post-cutoff titles (decision 4) | for ~400-800 papers, the title of a paper the same team published after the model's release, asked with the same options and candidates | how much the score rises from topic fit alone, with no possible memory | new | name matching in OpenAlex; few old or low-bin teams | medium: without it, labels pass too easily |
| Old-style multiple choice, title hidden | random same-field lists (title shown and hidden) and real teams with the title hidden, ~150 papers per bin (all of 4,097+) | comparison with the old team and our 10/5 run; the Q0 figure | kept, on a sample | -- | none: not used for labels |
| Likelihood | true list + 19 real-team lists, shared name format, teacher-forced after the open prompt under 4 titles: real, similar 1, similar 2, hidden; per-token log p with token-to-name offsets | forward evidence (first-author margin); closeness; the screen's objective | new (extends the gap step) | long names get low log p | low: cancels in real-vs-similar and in steered-vs-unsteered |
| Decision point | top-20 log probs and entropy at the last prompt position (same pass) | closeness; a signal for selective steering later | new | -- | none |
| Own first author | the model's first name, rewritten in the shared format, scored like the candidates | distance between the model's choice and the true first author | new | parsing the first name | low |
| Noise re-run | open answers of 400 papers at another batch size | how often answers change with no steering | new | -- | none |

### 3.2 How the options and titles are built

- **Real-team false lists:** author lists of 3 other papers in the dataset. Same field; same bin (4,097+ may use
  the neighbouring bin); same number of authors; year as close as possible first, title similarity as a
  tie-break; no author shared with the true list; each team used as a false list at most 3 times. These may come
  from any paper, because measuring builds nothing; the negatives used to build vectors come from dev papers only
  (plan_v2_steering.md 1), so no test paper's team shapes a vector.
- **One name format** for every option and candidate: initial + surname, e.g. "P. Shaver; H. Morgan; S. Wu". More
  than 8 authors: the first 8 + "et al." in every option.
- **Four orders** (a Williams design: ABDC, BCAD, CDBA, DACB): the true list sits once in each position, and each
  option follows each other option once. The few-shot examples rotate their answer letters. The old-style version
  keeps the old prompt, for comparison.
- **Title conditions:**

| Condition | Title shown | Picking the true team then means |
|---|---|---|
| real | the paper's own title | memory of the paper, topic fit, or fame |
| similar 1, similar 2 | the 1st and 2nd most similar titles (TF-IDF) in the same field, from papers sharing no author with any option; the true year kept | topic fit (weaker than the real title's) or fame |
| post-cutoff | a title the same team published after the model's release; the true year kept | topic fit at full strength, or fame; never memory |
| random | a random same-field title | fame or name style alone |
| hidden | none (field and year only) | the old control; likelihood on all papers, multiple choice on the sample |

Similar titles are only moderately similar: median TF-IDF cosine 0.226 for the most similar, 0.187 for the second,
and the most similar comes from a paper published a median of 10 years apart (verified).

### 3.3 Jobs, cost, outputs

| Job | Content | Estimate (batched / unbatched) |
|---|---|---|
| A | open answers, record-style answers, noise re-run | ~1 h / ~10 h |
| B | multiple choice, ~170k forward passes (+ post-cutoff titles, minutes) | ~1-2 h / ~7.5 h |
| C | likelihood, ~36k prompts x 20 continuations (+ post-cutoff titles, minutes) | ~1.5-2 h / not run unbatched |

A, B and C are independent and run in parallel if the partition allows (to check). Each is copied to the laptop as
soon as it ends. Outputs: data/runs/filter/<date>_qwen3-32b_v2-measure/ (A, B) and
data/runs/gap/<date>_qwen3-32b_v2-candidates/ (C), each with run.json and a generated README.md. The OpenAlex
fetch (CPU, before submission) writes data/prepared/post_cutoff_titles.csv.

## 4. Label stage (CPU): how "recognised" is decided

### 4.1 Two scores per paper

- **Multiple-choice score:** s_MC = mean over the 4 orders of the log-odds of the true letter under the real title,
  minus the same averaged over similar titles 1 and 2. Log-odds = ln(p / (1 - p)), p = probability of the true
  letter among A-D.
- **Likelihood score:** first-author margin FAM = log p(the true first author written first) minus the mean of the
  same for the 19 real-team first authors. s_LL = FAM(real) - mean(FAM(similar 1), FAM(similar 2)).

Worked example (illustrative numbers), "Is love a 'basic' emotion?": with the real title p(true letter) = 0.80
(log-odds 1.39); with the similar titles 0.45 and 0.40 (-0.20, -0.41). s_MC = 1.39 - (-0.31) = 1.70. Likelihood:
"P. Shaver" first gets log p -6.1, the 19 other first authors -9.0 on average, so FAM = 2.9; under the similar
titles FAM = 0.8 and 0.6, so s_LL = 2.9 - 0.7 = 2.2.

### 4.2 From a score to "recognised": the null

Without memory of the paper the score is not centred at 0, for two reasons: the real title fits the true team
better than any similar title (topic fit), and noise. The null models both.
1. **Noise:** n = (x(similar 1) - x(similar 2)) x 0.866, with a random sign per paper, where x is what the score
   uses (log-odds or FAM). The sign makes it centred (similar 1 is more similar than similar 2); 0.866 gives it the
   score's spread.
2. **Topic-fit shift:** the post-cutoff papers have the full topic fit and no possible memory. Their score
   s_pc = x(post-cutoff) - mean(x(similar 1), x(similar 2)) shows how high a score topic fit alone reaches. The
   label stage fits it as a smooth function of log citations (famous teams have stronger topic links) and adds it
   to the noise: null = shift(citations) + n.
3. **p-value:** the share of null values (paper's bin) that reach the paper's score. **q-value (Storey):** per
   bin, the expected share of false passes among papers called recognised at that p-value. Recognised = q < 0.1.

If decision 4 is "no", the shift is 0, too many papers pass, and every label count says so.

Why per bin, with an example: suppose chance lets 5% of the papers the model does not know pass. In the 0-2 bin
almost none of the 796 is known, so chance gives about 40 passes; if 50 pass, about 40 of them are false (q about
0.8) and none is called recognised. In a high bin where half of 800 are not known, chance gives about 20; if 400
pass, about 20 are false (q about 0.05) and they are recognised. One fixed per-paper threshold would mix mostly
false passes at the bottom with mostly true ones at the top, and Q4 would show a "trend" made by labels alone.

### 4.3 Ceiling and topic knowledge

- **Ceiling:** p(true letter) >= 0.9 under both similar titles. Multiple choice cannot decide; the likelihood test
  and recall do. (The strict rule called 146 of the 205 papers with HR2 <= 0.5 "not recognised", mostly because
  they were also right with the title hidden; verified.)
- **Topic knowledge:** the true team is picked under the similar titles more than under the random title (same
  null logic). Reported as its own group (decision 1).

### 4.4 Validity checks before any label is used (Q0)

| Check | Pass if | What it rules out |
|---|---|---|
| Known positives: recalled papers, and papers whose rare-name first author (name found in fewer than 5 papers) is named | at least 90% recognised by either test, or ceiling | a test that misses memory we can see |
| Known negatives: the post-cutoff papers themselves, scored against the calibrated null by cross-fitting | about 10% or fewer pass | a null that is still too easy |
| Multiple choice vs likelihood within each bin | agreement (kappa) above its permutation null | two tests measuring unrelated things |
| 50 papers read by hand, stratified by bin and group | parser, scorer and labels plausible | silent bugs |
| Single-author papers | reported separately | a group where team style cannot help |

The only manual work is the 50-paper reading; the labels themselves are statistics.

### 4.5 Groups and closeness

| Group | Rule | Use |
|---|---|---|
| guard | recalled | must not get worse |
| target | not recalled; forward evidence (likelihood q < 0.1) | main target; vectors built from targets that also pass multiple choice (all targets if fewer than ~200 build papers) |
| multiple choice only | not recalled; multiple-choice q < 0.1; no forward evidence | predicted not to respond |
| ceiling, undecided | not recalled; ceiling; no forward evidence | reported |
| unknown | not recalled; neither test; not ceiling | gains here are suspicious; made-up names checked |

Closeness inside the target: d = log p(the model's own first author) - log p(the true first author), both in the
shared format, first position, real title. Close = d <= 2 nats (fixed now, before steering); the shares within 2, 5
and 10 nats are reported per bin. Prediction: closer papers respond more.

The proposal's four failure profiles (section 3.3, Minyan) need sampling; these groups are a version without it:
| Proposal profile | Plan v2 group |
|---|---|
| direct recall | guard |
| reachable (wrong greedy answer, right one among samples) | splits off from target, multiple choice only and ceiling once Minyan's samples exist |
| recognised but unreachable | target, multiple choice only, ceiling (minus reachable); plan v2 separates them because only targets have forward evidence |
| not recognised | unknown |

### 4.6 Outputs and the label gate

data/runs/label/<date>_qwen3-32b_v2/: paper_labels.csv (scores, p, q, flags, group, closeness per paper);
bin_table.csv (per bin: estimated share of non-recognised papers, counts per group, the validity checks);
mde_table.csv (smallest detectable FA@1 gain, overall and per bin); figures/ (the Q0 figure: pass rate per bin
under each title condition, old test vs new); README.md; run.json. The label gate: plan_v2.md section 5.

## 5. What the old team did, and real teams vs co-author swaps

Old team, final paper (A6): GPT-4o; 4 options; random same-field false lists; asked once; no title control; 78.9%
chance-corrected accuracy even at 0-2 citations. "93.9% of recall failures are recognised" means: of the 8,342 papers
with HR2 > 0.5, 7,834 had the true list picked in that single question (their Table A35; read 2026-10-13). Their
repository notes (PAPER_EXPERIMENTS.md
section 6, not in the paper) add two harder versions: one author swapped (0.789 to 0.782 at 0-2, explained by the
centre-option shortcut) and a real collaborator swapped in ("drops but stays well above chance"; no numbers or
data released).

| | Real team (measure stage) | Co-author swap (later) |
|---|---|---|
| False list | the whole author list of another real paper: same field, bin, size, close year, no shared author | the true list with one name replaced by a real collaborator of the first author |
| Tests | which team wrote this paper | exactly who is on this paper |
| Removes | list style: every option is a real team | style and team identity: every option is the same team |
| Leaves | topic fit: handled by the similar and post-cutoff titles | the centre-option shortcut, unless all three false lists replace the same position |
| Needs | nothing: the 9,108 papers | co-author lists (OpenAlex, free; Semantic Scholar refused our key) |
| Example | "Is love a 'basic' emotion?": the true list against three other psychology teams of 3 | "P. Shaver; H. Morgan; S. Wu" against "P. Shaver; H. Morgan; C. Hazan" and two more lists, each changing the 3rd name |
| Role | the labels | a finer group, "knows the exact list", for papers that pass the real-team test |

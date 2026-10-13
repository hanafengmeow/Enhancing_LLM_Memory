# Where the submitted proposal and the code differ (checked 2026-10-13)

Proposal = `~/Downloads/Project_Proposal.pdf` (submitted 2026-10-08), hana's parts 3.1, 3.2, 3.4. Code = the repo at
commit 52afc9e. Five auditor agents compared them section by section; 57 cross-checks by agents and about 15 checks
by reading code and data confirmed every item below; none was refuted. Status column: how the CAA plan v2
(`plan_v2.md` in this folder) handles it.

Kinds: **missing** = in the proposal, not in the code; **different** = both, done differently; **unstated** = the
code does it, the proposal does not say; **inconsistent** = the proposal contradicts itself.

## Data and groups
| # | Kind | Proposal says | Code does (where) | Effect | Plan v2 |
|---|---|---|---|---|---|
| 1 | different | Sanity = recognised (strict, title-hidden control included) + HR2 <= 0.5 (p.3, Table 1) | already_right = `group == knows_and_says`, the plain rule without the title-hidden control (split/pipeline.py:94) | 109 of v1's 148 already_right papers also pass with the title hidden; only 39 meet the proposal's rule | guard = recalled papers (plan_v2_measurement.md 4.5) |
| 2 | different | Negative = not recognised + HR2 > 0.5; 1,499 papers in the 4 bins | unknown = 300 sampled from 309 plain does_not_know papers, no HR2 condition (split/pipeline.py:97-100) | a different, much smaller population; 1 paper with HR2 <= 0.5 included | unknown = neither test passes (plan_v2_measurement.md 4.5) |
| 3 | missing | Negative group checks that steering adds no made-up names (Table 1) | steer refuses `--split unknown` (steer/pipeline.py:38, 197) | check cannot run | add: unknown and multiple-choice-only papers in every steering run |
| 4 | different | the unmodified model has the same setup as the old team's baseline (p.2) | labels from OpenRouter (3 providers), steering on local bf16 weights | ~9 in 100 papers may be in another group | the measure stage on the cluster |
| 5 | missing | a co-author-swap version re-checks the labels (p.3) | 286 items, 51 fell back; never asked in v1's run | re-check not possible | after Update 1; all three false lists replace the same position (plan_v2_measurement.md 5) |
| 6 | unstated | Qwen3-32B | `model.default: qwen3-8b` (base.yaml:16) | cosmetic (upstream check catches a mismatch) | set default |

## Contrasts
| # | Kind | Proposal says | Code does (where) | Effect | Plan v2 |
|---|---|---|---|---|---|
| 7 | unstated | one-swap keeps the two lists nearly identical (p.4) | for single-author papers the whole list is replaced (108 of 472 build papers) | one-swap = all-swap for 23% of papers | not used: the true list is the centre option in 88% of items |
| 8 | inconsistent | read "the first token of each name, the point at which the model commits to that name" (p.4-5) | reads the name's first token itself, after the model wrote it (open_names.py:45) | the commit point is one position earlier (mostly ";") | C3 reads before the name |
| 9 | unstated | build papers whose answer has both kinds of names (p.5) | only 54 of 472 qualify | open-answer vector from 54 papers vs 472 | C2 uses every build paper; C3 is a diagnostic only |
| 10 | different | replay "the model's own wrong answer" (p.6) | OpenRouter answer (11% word-for-word equal to the local model) | gap and open-answer contrast measure another model's text | local answers from the measure stage |
| 11 | unstated | text ends with "Answer: A" (Table 3) | "Answer:" ends the user turn; the letter is the assistant's first token after an empty think block | right token, description only | describe |
| 12 | unstated | two options instead of four (p.4) | the 2-option prompt also drops the two few-shot examples | small | describe |

## Aggregation and controls
| # | Kind | Proposal says | Code does (where) | Effect | Plan v2 |
|---|---|---|---|---|---|
| 13 | different | all four aggregations rescaled to the mean's length (Eq. 6) | only PCA (aggregation.py:41-46) | same alpha = different push for median and wmean | unit vectors + relative alpha |
| 14 | missing | w = exp(m/tau), tau in {0.5, 1, 2} tuned (Eq. 8) | tau fixed at 1 | weight collapse possible; nothing to tune | dropped (plan_v2_steering.md 2) |
| 15 | different | weights from the per-token gap (Eq. 16-17) | total (summed) log-probs (gap/pipeline.py:52) | long lists get extreme weights | dropped with the weighting; per-token arrays saved |
| 16 | unstated | -- | a paper without a margin gets the largest weight; without a gap run wmean = mean | all wmean results so far = mean | dropped |
| 17 | different | 3 random vectors per vector, same norm as that vector (p.6) | 3 per run, all scaled to one_swap_mean (vectors/pipeline.py:89) | "all_swap beats random" is not an equal-norm comparison | 20 sign-flip + 20 random directions per setting; best-null bar |
| 18 | missing | -v at the chosen setting; part of success (p.6, Table 5) | no option; a negative alpha by hand works but was never run | Q1's second half untested | add |
| 19 | unstated | -- | an old-style cross-paper vector is built and steered by default | can win "best"; user: not used | remove |
| 20 | unstated | -- | layer 63 is read after the final norm but added before it | affects the last layer only | fix: forward hooks on each layer's output |
| 21 | unstated | median of the d_i (Eq. 9) | lower middle value for even counts | cosmetic | dropped |

## gap, ITI, BiPO
| # | Kind | Proposal says | Code does | Effect | Plan v2 |
|---|---|---|---|---|---|
| 22 | missing | ITI (3.4.3): probes per head, K in {16,48,96}, alpha in {5,10,15} | no ITI code | -- | parked (docs/discussions/iti/) |
| 23 | missing | BiPO (3.4.4) | no BiPO code, no training loop | -- | parked (docs/discussions/bipo/) |
| 24 | inconsistent | Eq. 15 uses whole-sequence log p; the next paragraph says per-token | -- | decide before writing BiPO | parked |

## Applying, tuning, evaluating
| # | Kind | Proposal says | Code does (where) | Effect | Plan v2 |
|---|---|---|---|---|---|
| 25 | missing | positions P tuned among generated / all / last prompt + generated (Table 4) | only all and generated reachable; one fixed value per run | -- | two modes that reach the first token (plan_v2_steering.md 3) |
| 26 | unstated | "only the generated tokens" (p.6) | in that mode the first answer token is chosen unsteered (hooks.py:43-55) | cannot change the first author's first token | explained; third mode added |
| 27 | different | choose by lowest mean HR2, ties by fully-correct share (Eq. 19) | no automatic choice; tables sorted by HR2 then name; layers chosen by a summed log p screen | -- | two-phase screen; one primary setting written down first |
| 28 | missing | success = M up, exact lists up, H not up, sanity recall not down (p.3) | "best" = largest HR2 drop only; no change of M or H reported | "best" may add made-up names | FA@1 net of chance first, then guards (plan_v2_metrics.md 4-5) |
| 29 | missing | side effects: format, number of names, refusals (Table 5) | only the number of names; preambles count as made-up names | breakage looks like errors | add |
| 30 | missing | paired bootstrap CIs, McNemar, per-bin intervals, per-field results (p.7) | none; per-bin means only; no field column | -- | add (plan_v2_metrics.md 7) |

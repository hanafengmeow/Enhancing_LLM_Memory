# Low-Frequency Knowledge Recovery and Recognition Misjudgements Across PopQA and Paper Author

**Status:** Independent analysis and pre-implementation decision report (Antigravity / Gemini, 2026-12-18).
**Companion table:** [2026-12-18_low_frequency_selection.csv](2026-12-18_low_frequency_selection.csv) (`180` rows covering `9` full PopQA `model x K` configurations and `8` Paper Author `model x K` configurations, LF line endings).
**Scope boundary:** Read-only analysis of existing committed runs and CPU post-processing rules. No new GPU inference, no paid API calls, no gold-dependent selection decisions, and no merging of distinct name spellings.

---

## 1. Main Conclusion

1. **Most pool-recoverable knowledge sits at frequency `1` and is blocked by `count_cand > count_greedy` (`Fact`, verified on `9` PopQA runs, `N = 14,267` per run).**
   Across `qwen3-32b`, `qwen2.5-72b`, and `llama-3.3-70b` at `K in {8, 16, 32}`, the merged candidate pool (`greedy + forced K`) contains `1,741` to `3,283` Greedy-missed answerable questions (`198` to `398` in the `1,399`-question cold slice `s_pop < 100`). Pure strict-frequency replacement (`freq`, requiring `count_cand > count_greedy`) recovers only `187` to `494` (`10.3%` to `16.7%`), and strict-frequency plus unary Yes/No veto (`veto`, requiring both `count_cand > count_greedy` and `A_cand > A_greedy`) recovers only `119` to `361` (`6.5%` to `12.2%`), blocking `87.8%` to `93.5%` of pool-recoverable facts. Because forced-start sampling enforces distinct initial tokens across branches, `52.9%` to `64.0%` (`1,738` to `1,895` items) of all pool-recoverable truths still appear **only once (`1/32`)** even at `K = 32` (`74.0%` to `79.4%` at `K = 8`).

2. **Do not relax `count_cand > count_greedy` using existing unary Yes/No log-odds `A` on non-empty Greedy answers (`CPU post-processing`, exploratory across full datasets).**
   Every tested post-hoc relaxation of the strict frequency gate under unary `A` fails to transfer across models and pool sizes:
   - Breaking frequency ties by raw `A` (`tie_veto_gap0`) drops net gain vs. Greedy from `+57` to `-12` on `qwen2.5-72b K=8` (paired `95%` CI vs. `veto`: `[-0.83, -0.13] pp`) and from `+78` to `-139` on `llama-3.3-70b K=8` (`[-1.89, -1.17] pp`).
   - Requiring a `+6.0` log-odds margin (`403:1` likelihood ratio) on frequency ties (`tie_veto_gap6`) is an in-sample `qwen3-32b` small-`K` artifact: it gains `+76` net items over `veto` on `qwen3-32b K=8` (`[+0.32, +0.74] pp`), stalls below pure `freq` at `qwen3-32b K=32` (`+289` vs. `+296`), yields zero gain on `qwen2.5-72b` (`+56 / +115 / +163` vs. `veto +57 / +122 / +162`), and causes a statistically significant loss on `llama-3.3-70b K=8` (`+33` vs. `veto +78`, CI `[-0.58, -0.06] pp`).
   - Allowing lower-frequency candidates at extreme margins (`gap10_any_freq`, `+10.0` log-odds or `22,026:1`) degrades monotonically as `K` grows `8 -> 16 -> 32` on all three models, falling below Greedy on `5 / 9` runs (`-189` net on `llama-3.3-70b K=32`, CI `[-3.20, -2.43] pp` vs. `veto`).
   - Overriding Greedy whenever `A_greedy < 0` (`"No" > "Yes"`) and `A_top1 > 0` (`veto_plus_self_rej_any`) collapses on `qwen2.5-72b K=32` (`+45` vs. `+162`, CI `[-1.10, -0.56] pp`) and `llama-3.3-70b K=8/16/32` (`-40 / -5 / +46` vs. `+78 / +139 / +213`). Restricting self-rejection strictly to all-unique pools (`veto_plus_self_rej_once`) avoids collapse (`+154 / +228` vs. `+122 / +209` on `qwen3-32b K=8/16`) but still trails `veto` on `qwen2.5-72b K=8/16` (`-5 / -6` items) and `llama-3.3-70b K=8/16` (`-18 / -11` items) and converges to `veto` at `K = 32`.

3. **Why low-frequency unary selection fails: four distinct mechanisms (`Fact` + `CPU diagnostic`).**
   Relaxing frequency exposes four failure modes that unary Yes/No scoring cannot separate from genuine memory recovery:
   - **Base-rate cliff and cross-model Yes/No miscalibration:** Comparable Greedy wrong-to-right odds drop from `3.39:1` on `qwen3-32b` (`10,039 : 2,965`) to `1.28:1` on `llama-3.3-70b` (`7,181 : 5,611`). Simultaneously, `qwen2.5-72b` assigns `A < 0` (`"No"`) to `22.20%` (`226 / 1,018`) of its own *correct* singleton Greedy answers, whereas `llama-3.3-70b` assigns `A > 0` (`"Yes"`) to `79.59%` (`5,715 / 7,181`) of its *wrong* Greedy answers.
   - **Topic-association vs. role-fidelity confusion (extreme-value inflation with `K`):** On multi-role works and academic papers, unary `A` scores topical association rather than exact role or authorship. Expanding `K` multiplies `1/K` topical distractors whose upper-tail scores beat true answers by `+10` to `+28` log-odds (`popqa:2131105`, `paper:225ab689f4`).
   - **Forced-start first-token mutations and surface clones:** Distinct-first-token forcing fabricates non-existent string mutations (`Jacob -> acob`, `Haiti -> Haïti`, `Vaughan F. R. Jones -> Victor / Vladimir / Vincent F. R. Jones`, `Deepak Pathak -> Daniel Pathak / Pathak Deepak / .Deepak Pathak`) that outscore the true spelling under unary `A` and remain distinct identities under `L1-L4` matching.
   - **Anti-default specificity bias on long-tail entities:** For low-popularity people (`s_pop < 150`, e.g., `popqa:2629754`, `popqa:787981`), both `A` and Comparative `B` systematically replace correct capital-city defaults (`Budapest`, `Tokyo`) with rarer provincial cities (`Kecskemét`, `Kolozsvár`, `Fukaya`, `Kawasaki`), producing net negative results across all `9 / 9` `raw_A` and `9 / 9` `raw_B` runs on cold PopQA.

4. **Simplest cross-task recommendation:**
   - **Keep zero-parameter `veto` (`count_cand > count_greedy` and `A_cand > A_greedy`) for all non-empty Greedy outputs.** Across all `17` completed configurations (`9` PopQA + `8` Paper Author), `veto` is the only rule that improves over Greedy in **`17 / 17` runs** while cutting pure-frequency losses by `56%–65%` on PopQA and `48%–63%` on Paper Author.
   - **Add only one zero-parameter extension (`Proposed, not run`) for empty Greedy abstentions (`|G_i| = 0`):** treat an abstaining Greedy output as `count_greedy = 0, A_greedy = 0` and admit candidates only when **repeated (`count_cand >= 2`) and positively recognized (`A_cand > 0`)**. Without an empty-Greedy clause, any equal-length replacement rule is structurally locked to zero recoveries on models that abstain under uncertainty (`olmo-3.1-32b`: `63.8%` empty Greedy overall, `78.4%` in cold `<=32` citations, hiding `597` `K=8` pool-recoverable authors; `llama-3.1-8b`: `82.7%` empty overall, `95.0%` in cold, hiding `1,283` `K=8` pool-recoverable authors).
   - **Do not pursue `1/K` singleton recovery unless adding a topic-canceling contrast (`Proposed, not run`):** if singleton recovery is tested next, test a single deterministic same-topic fact-swapped contrast `Delta_A(c) = A(c | q) - A(c | q_swap)` restricted to `count_greedy <= 1` on validation before any full-scale GPU run, with an explicit kill criterion on `llama-3.3-70b` and cold slices.

---

## 2. Data Provenance, Denominators, and Explicit Gaps

### 2.1 Committed Input Datasets (SHA-256 Verified)

- **PopQA (`N = 14,267` `qid`s; `13,068` distinct question strings; `1,399` cold `qid`s with `s_pop < 100`):**
  - `popqa/data/inputs/test.tsv` — SHA-256 `9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b`.
- **Paper Author (`N = 9,108` papers across `13` citation bins `0-2 .. 4097+` and `7,222` `block_id` clusters; `build = 3,446`, `tune = 1,833`, `test = 3,829`; cold `<= 32` citations `= 3,995` papers):**
  - `starts_choice/data/inputs/papers_build_v3.jsonl` — SHA-256 `f1b5761adf8344f889952e8db6f05024f46ad268178a4a69c91dd3485d2f9a4d`.
  - `starts_choice/data/inputs/papers_tune_v3.jsonl` — SHA-256 `742539cc9d8364daaff5e46633c14668f69795874bd2695d6327342665a783b9`.
  - `starts_choice/data/inputs/papers_test_v3.jsonl` — SHA-256 `b5ee3e98df3c70f2d2260d61c6bc4c856294c378c0d5a445055d8d2b00d0b449`.

### 2.2 Raw GPU Runs vs. CPU Post-Processing

- **PopQA Raw GPU runs (`18` complete `evaluate/` + `recognize/` runs on all `14,267` `qid`s):**
  - `qwen3-32b`: `answer/2026-12-09_qwen3-32b_greedy-all-subagent2`; `merge/2026-12-14_qwen3-32b_starts-first{8,16}` and `2026-12-09_qwen3-32b_starts-all2`; `recognize/2026-12-17_qwen3-32b_binary-k{8,16,32}-v1.shard*`; `evaluate/2026-12-17_qwen3-32b_select-binary-k{8,16,32}-v1` (`raw_A`); `evaluate/2026-12-18_qwen3-32b_select-comparative-k{8,32}-v2` and `2026-12-17_qwen3-32b_select-comparative-k16-v2` (`raw_B`).
  - `qwen2.5-72b`: `answer/2026-12-17_qwen2.5-72b_greedy-all-subagent2`; `merge/2026-12-17_qwen2.5-72b_starts-{first8,first16,all2}`; `recognize/2026-12-18_qwen2.5-72b_binary-k{8,16,32}-v1.shard*`; `evaluate/2026-12-18_qwen2.5-72b_select-binary-k{8,16,32}-v1` (`raw_A`); `evaluate/2026-12-18_qwen2.5-72b_select-comparative-k{8,16,32}-v2` (`raw_B`).
  - `llama-3.3-70b`: `answer/2026-12-17_llama-3.3-70b_greedy-all-subagent2`; `merge/2026-12-17_llama-3.3-70b_starts-{first8,first16,all2}`; `recognize/2026-12-18_llama-3.3-70b_binary-k{8,16,32}-v1.shard*`; `evaluate/2026-12-18_llama-3.3-70b_select-binary-k{8,16,32}-v1` (`raw_A`); `evaluate/2026-12-18_llama-3.3-70b_select-comparative-k{8,16,32}-v2` (`raw_B`).
- **Paper Author Raw GPU runs (`8` complete binary `recognize/` runs on all `9,108` papers, `8` official `tune` `score/` runs on `1,833` papers, plus `7`-model `answer/` + `people/` `K=8` pools):**
  - `qwen3-32b` (`K=8, 16, 32`): `people/2026-12-09_qwen3-32b_starts-{first8,first16,all}-v3c`, `recognize/2026-12-17_qwen3-32b_binary-k{8,16,32}-v1`, `select/2026-12-17_qwen3-32b_binary-k{8,16,32}-v1-select-v1`, `analysis/data/runs/score/2026-12-17_qwen3-32b_recognition-v1-binary-k{8,16,32}-v1-select-v1-tune`.
  - `qwen2.5-72b` (`K=8, 16, 32`): `answer/2026-12-08_qwen2.5-72b_starts-all-v3`, `people/2026-12-09_qwen2.5-72b_starts-{first8,first16,all}-v3`, `recognize/2026-12-17_qwen2.5-72b_binary-k{8,16,32}-v1`, `select/2026-12-17_qwen2.5-72b_binary-k{8,16,32}-v1-select-v1`, `analysis/data/runs/score/2026-12-17_qwen2.5-72b_recognition-v1-binary-k{8,16,32}-v1-select-v1-tune`.
  - `llama-3.3-70b` (`K=8, 16` complete; `K=32` shards still arriving on `origin/main` at cutoff): `answer/2026-12-16_llama-3.3-70b_starts-all-v3`, `people/2026-12-16_llama-3.3-70b_starts-first{8,16}-v3`, `recognize/2026-12-17_llama-3.3-70b_binary-k{8,16}-v1`, `select/2026-12-17_llama-3.3-70b_binary-k{8,16}-v1-select-v1`, `analysis/data/runs/score/2026-12-17_llama-3.3-70b_recognition-v1-binary-k{8,16}-v1-select-v1-tune`.
  - Additional `K=8` `answer/` + `people/` runs audited for Greedy abstention: `2026-12-16_qwen3-14b_starts-{all,first8}-v3`, `2026-12-16_mistral-small-3.2-24b_starts-{all,first8}-v3`, `2026-12-07_olmo-3.1-32b_starts-all-v3` + `2026-12-16_olmo-3.1-32b_starts-first8-v3`, and `2026-12-16_llama-3.1-8b_starts-{all,first8}-v3`.
- **Explicit gap disclosure:** Full `14,267`-item relaxation ladders, ceiling decompositions, and `2,000`-resample grouped bootstrap intervals are complete across all `9` PopQA runs. On Paper Author, exact `9,108`-paper `freq` and `veto` replacements, `9,108`-paper `A_cutoff_tune_cv_tau`, `A_equal`, and `freq_equal` evaluations (separating net `dPerfect = perfect - greedy_perfect` from gross `lost_perfect = greedy_perfect - kept_perfect`), `9,108`-paper `A_equal` stratifications by Greedy incumbent pool support (`greedy_single`, `greedy_rep`, `greedy_rest`), `1,833`-paper `tune` official out-of-fold `A_cutoff_tune_cv_tau` scores, `7`-model `9,108`-paper Greedy abstention / empty-pool ceilings, and option-level case tables are complete and verified. A secondary CPU batch computing per-missed-author `singleton` vs. `H_greedy = 0` sub-counts and `block_id` bootstrap intervals for intermediate margin/self-rejection relaxations on Paper Author was interrupted at cutoff and is omitted rather than approximated. Because full-dataset (`14,267` PopQA and `9,108` Paper Author) outcomes have already been inspected during diagnosis, all full-dataset post-processing comparisons are labeled **exploratory**.

---

## 3. What Recoverable Knowledge Is Blocked by `count_cand > count_greedy`?

### 3.1 Full PopQA Pool-Recoverable Ceiling Decomposition (`9` Runs, `N = 14,267`)

For each PopQA question where Greedy fails (`greedy_main_answer == 0.0`) but at least one option in `merge/options.jsonl.gz` is correct (`total_pool_recoverable`), we partition the item into five mutually exclusive regimes using `c_g = len(g_opt["candidates"])` and `c_true = max(len(o["candidates"]) for true options o)`:

- **`R0` Non-comparable Greedy:** `len(greedy_answers) != 1` or `normal_form(greedy_answers[0])` absent from `options` (`0` empty pools exist on `qwen3-32b`, `3` on `K=8` non-comparable).
- **`R1` Strictly higher true frequency (`c_true > c_g`):** subdivided into `R1a` recovered by `veto`, `R1b` top-frequency option is true (`freq` recovers) **but vetoed by unary `A` (`A_cand <= A_g`)**, and `R1c` a *wrong* option has even higher frequency than the true option.
- **`R2` Tied repeat (`c_true == c_g >= 2`):** true answer repeats, tied with wrong Greedy repeat.
- **`R3` Singleton vs. singleton (`c_true == 1` and `c_g == 1`):** subdivided into `R3a` **all-unique pool** (`max_freq == 1` across the entire pool) and `R3b` pool contains a repeated *wrong* non-Greedy distractor (`max_freq >= 2`).
- **`R4` Lower true frequency than Greedy (`c_true < c_g`):** true answer (almost always a `1/K` singleton, `R4a`) sits strictly below a repeated wrong Greedy trap (`c_g >= 2`).

| Model | K | Pool Recov. | Cold Recov. (`1,399`) | True Only `f=1` (`%`) | `R1a` `veto` OK | `R1b` `A`-Vetoed Truth | `R1c` Wrong Top-`f` | `R2` Tied `>=2` | `R3a` All-Unique (`A` / `B` top1) | `R3b` Wrong Repeat | `R4` `c_true < c_g` (`A` / `B` top1) | `R0` Non-Comp. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-32b` | 8 | 1,741 | 198 | 1,359 (`78.1%`) | 169 | 65 | 17 | 47 | 714 (`219` / `238`) | 143 | 429 (`123` / `105`) | 157 |
| `qwen3-32b` | 16 | 2,336 | 275 | 1,643 (`70.3%`) | 277 | 105 | 46 | 64 | 507 (`115` / `121`) | 303 | 833 (`181` / `160`) | 201 |
| `qwen3-32b` | 32 | 2,963 | 341 | 1,895 (`64.0%`) | 361 | 133 | 95 | 111 | 254 (`32` / `33`) | 524 | 1,241 (`209` / `170`) | 244 |
| `qwen2.5-72b` | 8 | 1,823 | 231 | 1,448 (`79.4%`) | 119 | 68 | 9 | 88 | 786 (`240` / `258`) | 155 | 447 (`130` / `134`) | 151 |
| `qwen2.5-72b` | 16 | 2,361 | 293 | 1,668 (`70.6%`) | 196 | 96 | 37 | 140 | 520 (`113` / `125`) | 306 | 872 (`167` / `173`) | 194 |
| `qwen2.5-72b` | 32 | 2,890 | 351 | 1,770 (`61.2%`) | 239 | 133 | 96 | 161 | 331 (`49` / `48`) | 359 | 1,348 (`199` / `225`) | 223 |
| `llama-3.3-70b` | 8 | 2,080 | 236 | 1,540 (`74.0%`) | 147 | 85 | 24 | 85 | 763 (`220` / `246`) | 175 | 636 (`148` / `134`) | 165 |
| `llama-3.3-70b` | 16 | 2,658 | 316 | 1,663 (`62.6%`) | 226 | 147 | 75 | 102 | 543 (`115` / `151`) | 269 | 1,078 (`193` / `181`) | 218 |
| `llama-3.3-70b` | 32 | 3,283 | 398 | 1,738 (`52.9%`) | 299 | 161 | 131 | 172 | 291 (`35` / `66`) | 310 | 1,633 (`224` / `230`) | 286 |

Three structural laws stand out from this decomposition:

1. **Forced-start diversity keeps most recovered truths at `freq = 1` even at `K = 32`.** Because each forced branch begins with a distinct initial token, a true entity with one canonical spelling cannot repeat across branches unless multiple initial tokens normalize to the same string (for example, leading articles or punctuation) or multiple gold aliases start with different tokens (`Flavius Arrianus` vs. `Arrian of Nicomedia`). Expanding `K` from `8` to `32` shifts items out of `R3a` (all-unique pools drop `714 -> 254` on `qwen3-32b`), **not** primarily into `R1a`, but into `R3b` (a *wrong* candidate repeats, `143 -> 524`) and `R4` (Greedy's own wrong answer repeats while the truth remains a singleton, `429 -> 1,241`, or `49.7%` of all pool-recoverable items on `llama-3.3-70b K=32`).
2. **What types of factual knowledge are blocked?** At `K = 8`, ranking PopQA relations by blocked pool-recoverable items (`c_true <= c_g`) yields the exact same two semantic families across all three models:
   - **Taxonomic hypernym traps (`genre`: `242–259` blocked items per model; `sport`: `122–179`; `country`: `131–135`):** Greedy repeats a coarse default (`rock`, `drama`, `football`), while the specific gold label (`Britpop`, `synth-pop`) appears once (`1/K`).
   - **Surface title-echo and famous-associate traps (`author`: `99–158`; `screenwriter`: `92–158`; `producer`: `148–159`):** Greedy repeats a title-echoed name or more famous collaborator, while the actual role-holder appears once (`1/K`).
   - **Worked raw examples (`Fact`, verified in `K=8` run files):**
     - `popqa:1683421` (*"Who is the author of Enchiridion of Epictetus?"*, Gold `["Arrian", "Arrian of Nicomedia", "Lucius Flavius Arrianus"]`): `qwen3-32b` Greedy outputs title-echo `Epictetus` (`freq = 3/8, A = +9.00`), while true chronicler `Flavius Arrianus` (`freq = 1/8, A = +13.50`) and `Arrian of Nicomedia` (`freq = 1/8, A = +11.00`) are `1/8` singletons. Both `raw_A` and `raw_B` recover the truth; both `freq` and `veto` block it.
     - `popqa:1272890` (*"Who is the father of Jason?"*, Gold `["Aeson"]`): `qwen3-32b` Greedy repeats Greek-myth prior `Zeus` (`freq = 3/8, A = +4.00`) over singleton `Aeson` (`freq = 1/8, A = +9.50`). `raw_A` recovers `Aeson`; `freq` and `veto` block it.
     - `popqa:2863305` (*"What genre is Oasis?"*, Gold `["Britpop", "British pop", "Brit-pop"]`): Greedy repeats `rock` (`3/8` across all three models; `A = +16.50 / +19.12 / +24.62`), while `Britpop` appears at `freq = 1/8` with higher recognition (`A = +18.38 / +19.50 / +25.50`). Both `raw_A` and `raw_B` recover `Britpop` in all three models; `freq` and `veto` block it in all three.
     - Paper Author `858bb5d6bfc20a93740931f546de21ea64cef1f6` (`tune`, `3-4` citations, *"Spontaneous violation of Lorentz and CPT symmetry"*, sole gold author `["D. Colladay"]`): Greedy gets `M = 0` across all three models by naming frequent collaborator `Alan Kostelecký` plus a co-author (`Matthew Mewes` or `Robert Potting`). True sole author `D. Colladay` / `David Colladay` appears at `freq = 1/8` on `qwen3-32b` (`A = +11.75` and `+11.25`) and `qwen2.5-72b` (`A = +15.50`), blocked by `freq`/`veto` (`Alan Kostelecký` spellings dominate top `A` at `+14.75 .. +23.12`), yet recovered by `A_cutoff_tune_cv_tau` when multiple positive names above `tau` are emitted.
3. **Unary `A` also blocks `28%–36%` of valid high-frequency recoveries (`R1b = 65..161` items per run).** Whenever `freq` already selects a true higher-frequency answer (`R1a + R1b`), `veto` rejects `65 / 234` (`27.8%`) on `qwen3-32b K=8`, `133 / 372` (`35.8%`) on `qwen2.5-72b K=32`, and `161 / 460` (`35.0%`) on `llama-3.3-70b K=32` because `A_cand <= A_greedy`.

### 3.2 Paper Author Length- and Abstention-Blocked Knowledge Across `7` Models (`N = 9,108`)

On multi-author Paper Author, strict 1-to-1 slot replacement (`|S_i| = |G_i|`) faces a second hard barrier beyond candidate frequency: whenever Greedy abstains (`|G_i| = 0`, outputting `"none"` or a refusal) or outputs only a partial subset of true authors with zero hallucinated slots (`H_greedy = 0, U_greedy > 0`), **no 1-to-1 replacement can increase `M`**. Auditing all `7` models with completed `answer/` and `K = 8` `people/` runs across all `9,108` papers (`3,995` cold papers in `0-2 .. 17-32` citations) reveals an extreme split across model families:

| Model (`starts-all-v3` + `first8`) | Empty Greedy (`All 9,108`) | Empty Greedy (`Cold 3,995`) | Partial True (`H=0, U>0`) | Pool-Recoverable True `M` Inside Empty-Greedy `K=8` Pools |
|---|---:|---:|---:|---:|
| `qwen2.5-72b` | `0` (`0.0%`) | `0` (`0.0%`) | `31` | `0` |
| `mistral-small-3.2-24b` | `3` (`0.0%`) | `1` (`0.0%`) | `17` | `1` |
| `qwen3-32b` | `53` (`0.6%`) | `43` (`1.1%`) | `27` | `0` |
| `llama-3.3-70b` | `87` (`1.0%`) | `77` (`1.9%`) | `26` | `1` |
| `qwen3-14b` | `219` (`2.4%`) | `121` (`3.0%`) | `16` | `16` |
| `olmo-3.1-32b` | `5,807` (`63.8%`) | `3,131` (`78.4%`) | `17` | **`597`** |
| `llama-3.1-8b` | `7,532` (`82.7%`) | `3,796` (`95.0%`) | `11` | **`1,283`** |

Any pure replacement rule (`freq` or `veto` zipping `g_in_pool` against `new_cands`) is structurally locked to **`0` recovered authors** out of `1,283` (`llama-3.1-8b`) and `597` (`olmo-3.1-32b`) already present in their `K = 8` forced-start pools.

---

## 4. What Is Lost When Relaxing the Frequency Condition?

### 4.1 Full PopQA Relaxation Ladder Across `9` Configurations (`N = 14,267`)

We evaluate `12` fixed rules on identical comparable conventions (`len(greedy_answers) == 1` and `normal_form(greedy_answers[0])` present in `merge/options.jsonl.gz` for post-processing rules; official `evaluate/questions.jsonl.gz` outputs for `raw_A` and `raw_B`). Uncertainty intervals use `2,000` paired bootstrap resamples grouped by `subject_key` (fallback `question` string), seed `42`. `exact_net` scores normalized exact string equality (`normal_form(pred) == normal_form(gold)`) to verify that gains are not Mallen substring-containment artifacts; `cold_net` restricts to `s_pop < 100` (`N = 1,399`).

| Model | K | `freq` Net | `veto` Net | `tie_gap0` Net (`vs_veto` CI) | `tie_gap6` Net (`vs_veto` CI) | `self_rej_once` Net (`vs_veto` CI) | `self_rej_any` Net (`vs_veto` CI) | `B_once` Net (`vs_veto` CI) | `gap10_any` Net (`vs_veto` CI) | `raw_A` Net | `raw_B` Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-32b` | 8 | `+124` | `+122` | `+132` (`[-0.23,+0.36]`) | **`+198`** (`[+0.32,+0.74]`) | `+154` (`[+0.05,+0.40]`) | `+157` (`[+0.03,+0.46]`) | `+158` (`[-0.04,+0.53]`) | `+149` (`[-0.06,+0.45]`) | `-84` | `+5` |
| `qwen3-32b` | 16 | `+212` | `+209` | `+206` (`[-0.26,+0.22]`) | **`+245`** (`[+0.07,+0.43]`) | `+228` (`[+0.00,+0.26]`) | `+219` (`[-0.13,+0.28]`) | `+222` (`[-0.13,+0.30]`) | `+150` (`[-0.71,-0.11]`) | `-173` | `-12` |
| `qwen3-32b` | 32 | **`+296`** | `+280` | `+282` (`[-0.18,+0.21]`) | `+289` (`[-0.07,+0.20]`) | `+280` (`[-0.08,+0.07]`) | `+265` (`[-0.29,+0.06]`) | `+270` (`[-0.20,+0.05]`) | `+140` (`[-1.30,-0.65]`) | `-294` | `-154` |
| `qwen2.5-72b` | 8 | `+25` | `+57` | **`-12`** (`[-0.83,-0.13]`) | `+56` (`[-0.29,+0.27]`) | `+52` (`[-0.27,+0.18]`) | `+28` (`[-0.48,+0.06]`) | **`+91`** (`[-0.04,+0.56]`) | `+31` (`[-0.49,+0.14]`) | `-290` | `-35` |
| `qwen2.5-72b` | 16 | `+81` | **`+122`** | `+69` (`[-0.64,-0.09]`) | `+115` (`[-0.25,+0.16]`) | `+116` (`[-0.18,+0.10]`) | `+41` (`[-0.83,-0.32]`) | `+109` (`[-0.30,+0.14]`) | `-18` (`[-1.32,-0.64]`) | `-439` | `-83` |
| `qwen2.5-72b` | 32 | `+154` | `+162` | `+137` (`[-0.39,+0.04]`) | **`+163`** (`[-0.16,+0.18]`) | `+162` (`[-0.09,+0.10]`) | `+45` (`[-1.10,-0.56]`) | `+145` (`[-0.27,+0.02]`) | `-65` (`[-1.95,-1.23]`) | `-607` | `-213` |
| `llama-3.3-70b` | 8 | `+29` | **`+78`** | **`-139`** (`[-1.89,-1.17]`) | **`+33`** (`[-0.58,-0.06]`) | `+60` (`[-0.31,+0.05]`) | `-40` (`[-1.08,-0.58]`) | `+59` (`[-0.44,+0.18]`) | `-93` (`[-1.54,-0.86]`) | `-950` | `-240` |
| `llama-3.3-70b` | 16 | `+123` | **`+139`** | **`-2`** (`[-1.31,-0.69]`) | `+112` (`[-0.40,+0.00]`) | `+128` (`[-0.22,+0.04]`) | `-5` (`[-1.26,-0.77]`) | `+129` (`[-0.33,+0.17]`) | `-142` (`[-2.36,-1.61]`) | `-1,159` | `-272` |
| `llama-3.3-70b` | 32 | **`+223`** | `+213` | `+185` (`[-0.40,+0.01]`) | `+212` (`[-0.16,+0.13]`) | `+213` (`[-0.06,+0.06]`) | `+46` (`[-1.40,-0.95]`) | `+210` (`[-0.18,+0.14]`) | `-189` (`[-3.20,-2.43]`) | `-1,389` | `-432` |

*(Full counts of `changed_items`, `recovered`, `lost`, `exact_net`, `cold_net`, and `vs_freq` intervals for all `12` rules are in [2026-12-18_low_frequency_selection.csv](2026-12-18_low_frequency_selection.csv).)*

### 4.2 Paper Author Frequency-Gated vs. Frequency-Free Unary Selection (`8` Runs)

On Paper Author, two distinct frequency-free unary `A` selectors exist, and distinguishing them is essential:

1. **`A_cutoff_tune_cv_tau` (`starts_choice/select/*-select-v1`):** Selects every pool spelling with `A >= tau`, where `tau` maximizes `M` subject to `H <= H_greedy` on the `tune` split (`1,833` papers) via `5`-fold out-of-fold cross-validation grouped by `block_id` (`seed = 42`), and is refitted on all of `tune` and frozen for `build` (`3,446`) and `test` (`3,829`). Removing both the frequency gate and per-paper length constraint boosts author Coverage (`+3.57` to `+5.47 pp` across `9,108` papers; `+2.38` to `+4.23 pp` on `tune`) **at the cost of negative Project Recall (`M / (M + H + U)`) in `8 / 8` `tune` runs (`-0.24` to `-1.35 pp`) and `8 / 8` full `9,108`-paper runs (`-0.03` to `-1.59 pp`)**, while damaging nearly every originally perfect paper (`lost_perfect = greedy_perfect - kept_perfect` reaches `126–128 / 128` on `qwen3-32b`, `226–228 / 229` on `qwen2.5-72b`, and `151–152 / 157` on `llama-3.3-70b`; note that gross `lost_perfect` exceeds net `-dPerfect = greedy_perfect - perfect` whenever newly created perfect papers offset damaged ones).
2. **`A_equal` (equal-Greedy-length top-`|G_i|` reselection by `A`, no frequency gate):** Fixes each paper's output count to `|G_i|` by selecting the top `|G_i|` pool spellings in `(-A, option_id)` order. On the weakest generator (`qwen3-32b`), `A_equal` outperforms `veto` on `dRecall_pp` (`+0.64 / +0.72 / +0.76 pp` vs. `veto +0.32 / +0.53 / +0.64 pp`), though it damages `3.5x–5.1x` as many Greedy-perfect papers (`lost_perfect = 86 / 90 / 91` of `128` vs. `veto 17 / 25 / 26`). **However, on stronger generators `A_equal` breaks down for the exact same reasons as on PopQA:** on `qwen2.5-72b`, `A_equal` trails `veto` by `-0.35` to `-0.85 pp` (`+0.21 / +0.08 / -0.05 pp` vs. `veto +0.55 / +0.80 / +0.80 pp`, falling below Greedy at `K = 32` and losing `168 / 180 / 183` of `229` perfect papers vs. `veto 32 / 38 / 54`), and on `llama-3.3-70b K = 16`, `A_equal` (`+0.51 pp`, `lost_perfect = 134 / 157`) trails both `veto` (`+0.84 pp`, `lost_perfect = 48`) and pure `freq_equal` (`+0.66 pp`, `lost_perfect = 70`).

Stratifying `A_equal` across all `9,108` papers by **Greedy incumbent support in the pool**—`greedy_single` (every Greedy name appears in the pool with `candidates == 1`), `greedy_rep` (all Greedy names appear in the pool and at least one has `candidates >= 2`), and `greedy_rest` (empty Greedy or at least one Greedy spelling absent from the pool)—pinpoints where frequency-free `A` helps versus hurts:

| Model | K | `veto` (`9,108`) Net `M` / `dRecall` / `dPerf` (`LostP`) | `A_cutoff_tune_cv_tau` (`9,108`) Net `M` / `dRecall` / `dPerf` (`LostP`) | `A_equal` (`9,108`) Net `M` / `dRecall` / `dPerf` (`LostP`) | `A_equal` on `greedy_single` (`n`, `dRecall`, `dPerf`) | `A_equal` on `greedy_rep` (`n`, `dRecall`, `dPerf`) |
|---|---:|---|---|---|---|---|
| `qwen3-32b` | 8 | `+215` / `+0.32 pp` / `-15` (`17`) | `+1,072` / `-0.19 pp` / `-124` (`126`) | `+596` / `+0.64 pp` / `-71` (`86`) | `2,572`, **`+1.46 pp`**, `-14` | `3,159`, **`-0.58 pp`**, `-56` |
| `qwen3-32b` | 16 | `+340` / `+0.53 pp` / `-23` (`25`) | `+1,183` / `-0.39 pp` / `-126` (`128`) | `+676` / `+0.72 pp` / `-81` (`90`) | `1,912`, **`+1.80 pp`**, `-16` | `3,970`, **`-0.30 pp`**, `-63` |
| `qwen3-32b` | 32 | `+390` / `+0.64 pp` / `-20` (`26`) | `+1,259` / `-0.49 pp` / `-124` (`127`) | `+690` / `+0.76 pp` / `-84` (`91`) | `1,385`, **`+2.00 pp`**, `-13` | `4,692`, **`-0.08 pp`**, `-69` |
| `qwen2.5-72b` | 8 | `+402` / `+0.55 pp` / `-26` (`32`) | `+1,231` / `-1.02 pp` / `-223` (`226`) | `+560` / `+0.21 pp` / `-157` (`168`) | `3,775`, **`+1.23 pp`**, `-34` | `5,288`, **`-0.52 pp`**, `-123` |
| `qwen2.5-72b` | 16 | `+561` / `+0.80 pp` / `-30` (`38`) | `+1,287` / `-1.34 pp` / `-225` (`228`) | `+581` / `+0.08 pp` / `-168` (`180`) | `2,783`, **`+1.58 pp`**, `-19` | `6,280`, **`-0.59 pp`**, `-149` |
| `qwen2.5-72b` | 32 | `+626` / `+0.80 pp` / `-49` (`54`) | `+1,232` / `-1.59 pp` / `-222` (`228`) | `+545` / `-0.05 pp` / `-173` (`183`) | `2,065`, **`+1.81 pp`**, `-10` | `6,998`, **`-0.61 pp`**, `-163` |
| `llama-3.3-70b` | 8 | `+481` / `+0.54 pp` / `-27` (`29`) | `+974` / `-0.03 pp` / `-140` (`151`) | `+835` / `+0.55 pp` / `-124` (`130`) | `4,723`, **`+1.49 pp`**, `-23` | `3,961`, **`-0.91 pp`**, `-102` |
| `llama-3.3-70b` | 16 | `+798` / `+0.84 pp` / `-45` (`48`) | `+828` / `-0.43 pp` / `-137` (`152`) | `+847` / `+0.51 pp` / `-130` (`134`) | `3,699`, **`+1.81 pp`**, `-15` | `4,985`, **`-0.74 pp`**, `-116` |

*(In the table above, `dPerf = perfect - greedy_perfect` is the net change in perfect papers, whereas `LostP = greedy_perfect - kept_perfect` is gross originally-perfect papers damaged. On `tune` `1,833` validation papers, official `A_cutoff_tune_cv_tau` gives `net M = +109 / +132 / +150` and `dRecall = -1.01 / -1.21 / -1.23 pp` on `qwen3-32b`, `net M = +152 / +172 / +171` and `dRecall = -1.05 / -1.25 / -1.35 pp` on `qwen2.5-72b`, and `net M = +132 / +126` and `dRecall = -0.24 / -0.58 pp` on `llama-3.3-70b`.)*

Two sharp lessons follow from this stratification:
- On **`greedy_rep` papers** (where Greedy holds at least one repeated incumbent `c_g >= 2`), frequency-free `A_equal` **loses Project Recall in `8 / 8` runs (`-0.08` to `-0.91 pp`)** and accounts for **`79%–94%` of the net perfect-paper drop (`dPerf = -56` to `-163`)**, because forced-start clones and same-field stars overwrite repeated true authors.
- On **`greedy_single` papers** (where every Greedy incumbent has `c_g = 1`), `A_equal` gains `+1.23` to `+2.00 pp` within-group Recall (`8 / 8` runs)—**but note that `greedy_single` restricts only Greedy's own names to `c_g = 1`, not the challenger pool!** Many challengers on `greedy_single` papers have `c_cand >= 2 > c_g = 1` and are *already* captured by strict-frequency `veto`, while the dataset-wide contribution of `A_equal` on `greedy_single` shrinks monotonically with `K` (`+0.41 -> +0.30 pp` on `qwen3-32b`; `+0.51 -> +0.41 pp` on `qwen2.5-72b`; `+0.77 -> +0.73 pp` on `llama-3.3-70b`) as `greedy_single` papers migrate into `greedy_rep` (`2,572 -> 1,385` on `qwen3-32b`).

### 4.3 Four Concrete Misjudgement Mechanisms and Raw Counterexamples

#### Mechanism 1: Base-Rate Cliff and Cross-Model Yes/No Miscalibration (`K = 8` PopQA Diagnostic)

| Model (`K = 8`, Comparable Questions) | True Greedy `A < 0` Overall | True Greedy `A < 0` (`f = 1`) | True Greedy `A < 0` (`f >= 2`) | Wrong Greedy `A < 0` Overall | `tie_veto_gap6` (`rec` / `lost` / `net`) | Worst `tie_veto_gap6` Relations (`net`) |
|---|---:|---:|---:|---:|---:|---|
| `qwen3-32b` (`2,965` right / `10,039` wrong) | `137 / 2,965` (`4.62%`) | `76 / 681` (`11.16%`) | `61 / 2,284` (`2.67%`) | `3,199 / 10,039` (`31.87%`) | `+146 / -70 / +76` | `occupation -1`, `sport -1`, `place of birth -1` |
| `qwen2.5-72b` (`3,849` right / `9,164` wrong) | `400 / 3,849` (`10.39%`) | **`226 / 1,018` (`22.20%`)** | `174 / 2,831` (`6.15%`) | `4,350 / 9,164` (`47.47%`) | `+191 / -192 / -1` | `sport -28`, `producer -19`, `place of birth -8` |
| `llama-3.3-70b` (`5,611` right / `7,181` wrong) | `268 / 5,611` (`4.78%`) | `110 / 1,116` (`9.86%`) | `158 / 4,495` (`3.52%`) | **`1,466 / 7,181` (`20.41%`)** | `+142 / -187 / -45` | `producer -22`, `director -21`, `screenwriter -20`, `composer -8` |

No fixed threshold (`0.0`) or fixed log-odds margin (`+6.0`) calibrates across these three models: `qwen2.5-72b` self-rejects `22.2%` of its own correct singleton Greedy answers, while `llama-3.3-70b` affirms `79.6%` of its wrong Greedy answers and suffers `+6.0`+ log-odds reversals on multi-credit works.

#### Mechanism 2: Topic-Association Extreme-Value Reversals (Defeats `gap10` and `self_rej`)

- **PopQA `popqa:2131105`** (*"Who was the screenwriter for Labyrinth?"*, Gold `["Terry Jones", "Terence Graham Parry Jones", "Jim Henson"]`): On `llama-3.3-70b K=8`, Greedy outputs `Terry Jones` across **all `8 / 8` branches**, yet unary Yes/No assigns `Terry Jones` **`A = -12.50`** (`"No"` by `12.5` log-odds) while assigning `1/8` non-writer `James V. Hart` **`A = +15.50`** (`+28.0` log-odds reversal!). Comparative `B` preserves `Terry Jones`, and `veto` preserves `Terry Jones` solely via `count_cand > count_greedy`.
- **Paper Author `225ab689f41cef1dc18237ef5dab059a49950abf`** (`tune`, `2049-4096` citations, *"Curiosity-Driven Exploration by Self-Supervised Prediction"*, Gold `["Deepak Pathak", "Pulkit Agrawal", "Alexei A. Efros", "Trevor Darrell"]`): On `llama-3.3-70b K=8`, Greedy names all `4 / 4` authors perfectly. Unary `A` assigns true co-authors `Trevor Darrell` (`freq = 4/8`) **`A = -5.00`** and `Alexei A. Efros` (`freq = 3/8`) **`A = -10.00`**, while assigning `1/8` non-author `Yuri Burda` (author of a *subsequent* curiosity paper) **`A = +13.25`**, `Dhiraj Gandhi` **`A = +8.75`**, and `1/8` forced-start clones `Pathak Deepak` **`+16.37`**, `.Deepak Pathak` **`+14.50`**, and `Déborah Pathak` **`+10.13`**. Any rule without `count_cand > count_greedy` (including `gap10_any_freq`, `veto_plus_self_rej_any`, `A_equal`, and `A_cutoff_tune_cv_tau`) destroys `2` to `3` true co-authors on this `4 / 4` Greedy-perfect paper.

#### Mechanism 3: Forced-Start First-Token Mutations and Surface Clones

- **Paper Author `db633235ba555def7372ce53507a4368a94db393`** (`tune`, `1025-2048` citations, *"A polynomial invariant for knots via von Neumann algebras"*, Gold `["V. Jones"]`): Greedy is `1 / 1` perfect across all three models (`Vaughan F. R. Jones` / `Vaughan Jones`). On `qwen3-32b K=8`, forced initial tokens fabricate `Vaughn Jones (+15.25)`, `Victor F. R. Jones (+14.75)`, `Vladimir F. R. Jones (+11.00)`, and `Vincent F. R. Jones (+10.00)` alongside `Vaughan F. R. Jones (freq=2, +16.25)`. Because `Victor`, `Vladimir`, and `Vincent` have distinct full given names, they are **distinct `L1-L4` identities** (not same-person abbreviations), collapsing `A_cutoff_tune_cv_tau` Project Recall from `100%` to `20%`.
- **PopQA `popqa:1695842`** (*"Who is the father of Levi?"*, Gold `["Jacob", "Israel", "Ya'akov"]`): On `llama-3.3-70b K=8`, forced-start first-letter truncation `acob` (`freq = 1/8, A = +18.75`) outscores true `Jacob` (`freq = 3/8, A = +17.88`). Comparative `B` and `veto` both preserve `Jacob`.
- **PopQA `popqa:1332334`** (*"In what country is Babino, Haiti?"*, `s_pop = 45`, Gold `["Haiti", "Republic of Haiti", "ht"]`): Across **all three models** at `K = 8`, unary `A` ranks `1/8` diacritic `Haïti` (`+12.00 / +23.50 / +14.62`) above higher-frequency ASCII `Haiti` (`+8.50 / +22.75 / +14.38`), failing PopQA's ASCII gold list; Comparative `B` and `veto` preserve `Haiti` in all three models.

#### Mechanism 4: Anti-Default Specificity Bias on Cold Biographical Facts (Defeats Both `A` and `B`)

- **Generality check on non-authorship long-tail facts (`place of birth`):**
  - `popqa:2629754` (*"In what city was Ferenc Paragi born?"*, `s_pop = 147`, Gold `["Budapest"]`): Greedy correctly outputs national capital `Budapest` in all three models (`A = +4.75 / +1.00 / +16.00`), while **both `raw_A` and `raw_B`** switch to provincial cities in all three models (`Kecskemét +7.50` / `Székesfehérvár +5.50` on `qwen3-32b`; `Kolozsvár +9.88` on `qwen2.5-72b`; `Kolozsvár +17.62` / `Pécs +15.25` on `llama-3.3-70b`).
  - `popqa:787981` (*"In what city was Kazuhiro Suzuki born?"*, `s_pop = 78`, Gold `["Tokyo"]`): Greedy correctly outputs `Tokyo` (`A = -0.50` on `qwen3-32b`, `-5.25` on `qwen2.5-72b`, `+16.37` on `llama-3.3-70b`), while **both `raw_A` and `raw_B`** replace `Tokyo` with `Fukaya (+7.25)`, `Okayama (+6.50)`, `Toyama (+3.25)`, or `Kawasaki (+17.38)`. Note that on `qwen3-32b` and `qwen2.5-72b`, `Tokyo` even receives `A < 0`, defeating `self_rej` rules whenever `Tokyo` has `freq = 1`!

#### Rival Explanation Check: Extraction and Substring Scoring Confounds

Two measurement artifacts exist in PopQA `main_correct` but **do not** explain the cross-model failure of low-frequency relaxation (verified via `exact_net` in [2026-12-18_low_frequency_selection.csv](2026-12-18_low_frequency_selection.csv)):
1. **Multi-answer Greedy asymmetry (`R0`):** On `popqa:71982` (*"What is Kiko Mizuhara's occupation?"*, Gold `["actor", "actress"]`), Greedy outputs two items `["model", "actress"]` (`ok = 1.0`), whereas single-choice `A` and `B` must pick one option (`"model"`, `A = +15.00 > "actress" +3.50`, `ok = 0.0`). Our comparable post-processing rules hold `R0` untouched, so multi-answer extraction contributes `0` losses to `tie_veto_*`, `self_rej_*`, or `gap*`.
2. **Mallen two-letter substring containment:** On `popqa:5530825` (*"In what country is Asian Highway Network?"*, Gold includes ISO codes `"TR"`, `"IN"`, `"CN"`), `"multiple countries in Asia"` (`A = +18.00`) scores `1.0` under `main_correct` because normalized `"multiple countries in asia"` contains `"tr"` (`counTRies`) and `"in"` (`in asia`). Under strict `exact_net`, every low-frequency relaxation degrades *even more sharply* (`raw_A` on `llama-3.3-70b K=32`: `main_correct net = -1,389`, `exact_net = -1,928`).

---

## 5. Independent Limitations of Codex Commit `d5d3c360`

Codex commit `d5d3c360` (`docs/discussions/codex/design/2026-12-18_codex_selection_evidence.md`) makes a valuable contribution by testing temperature-sampled candidate pools (`T in {0.7, 1.0, 1.3, 1.6}`) and introducing a within-paper count-matched diagnostic on `qwen3-32b` across `9,108` papers. However, five methodological and structural limitations restrict what can be concluded from `d5d3c360`:

1. **Post-treatment conditioning in `match_32_count_matched` leaks `A`'s paper-level stopping oracle into the frequency baseline.**
   `match_32_count_matched` grants pure frequency the exact integer number of swaps `m_i` that `A` accepted *on each individual paper `i`* (`12,905` swaps on the exact same `6,657` papers, leaving the exact `2,451` papers with `m_i = 0` untouched). Deciding *which papers* receive `m_i = 0` vs. `m_i > 0`—in particular, vetoing edits on Greedy-correct papers—is the core recognition signal of `veto`. Furthermore, on every paper where `m_i = 0` or `m_i` equals all frequency-eligible pairs on that paper, `match_32_count_matched` and `forced_32_both_scored_A` execute the **identical set of edits** by construction; they can differ only on papers with `>= 2` eligible pairs where `0 < m_i < eligible_i`. (On single-answer PopQA where `m_i in {0, 1}`, an analogous per-item count-matched control would equal `veto` identically and report `0.000 pp` difference by tautology, even when `veto` beats global budget-matched frequency expectation `+162` vs. `+86.7` on `qwen2.5-72b K=32`.) Shrinking `+0.416 pp` to `+0.051 pp` therefore isolates *within-paper slot ranking given `A`'s stopping oracle*, **not** how much of `A`'s gain comes from "making fewer edits." Separating global edit volume from recognition requires an `A`-free global budget control (for example, raising the global count gap `count_cand - count_greedy >= delta_c` to match `~12,905` total swaps without reading `A`).

2. **Single-model (`qwen3-32b`) scope understates `A`'s veto value on stronger generators.**
   `d5d3c360` evaluates only `qwen3-32b` (`Greedy M = 1,191`), the weakest of the three scored generators. On `qwen2.5-72b` (`Greedy M = 2,006`), `A`'s veto increment over `freq` on `9,108` papers is **`+0.667 pp` Recall at `K = 16` (`+137` net `M`, `+60` perfect papers saved) and `+0.653 pp` at `K = 32` (`+147` net `M`, `+52` perfect papers saved)**—`1.6x` larger than on `qwen3-32b` (`+0.416 pp`). Likewise on PopQA `K = 8`, `qwen3-32b` is the *only* model where `veto` does not beat `freq` (`-0.014 pp`), whereas on `qwen2.5-72b` (`+0.224 pp`) and `llama-3.3-70b` (`+0.343 pp`) higher Greedy precision makes `freq` nearly neutral (`+25` and `+29`) and makes `A`'s veto decisive (`+57` and `+78`). Whether `T = 0.7` pure frequency (`t07_100_freq`) matches `Forced + A` must be tested on `qwen2.5-72b` and `llama-3.3-70b`, where unvetoed frequency loses `2x–3x` more true incumbents.

3. **Cross-source `both_scored` intersection (`Forced 32 intersect T=0.7`) induces severe survivor bias.**
   In `selection_full.csv`, `t07_100_freq` proposes `16,882` swaps across `7,381` papers, of which `5,444` swaps (`32.2%`) across `3,576` papers (`39.3%`) lack a stored `A` score in the `Forced 32` pool. Simply restricting `t07_100_freq` to `t07_100_both_scored_freq`—before applying `A` at all—drops `recovered` from `561` to `437` (`-124` true authors) while dropping `lost` only from `159` to `123` (`-36`), meaning the **excluded `T = 0.7`-only pairs carry a `3.44 : 1` (`124 : 36`) recovery-to-loss ratio**. Conversely, pairs inside `both_scored` have *already* survived two distinct generation filters (`T = 0.7` repeat AND presence in `Forced 32`), leaving far fewer false positives for `A` to veto (`-0.011 pp`). Hence `both_scored` neither measures `A` on natural `T = 0.7` proposals nor estimates performance on the `3,576` affected papers.

4. **One-pass non-rematched zipping (`Do not repair or rematch rejected pairs`) conflates pair indexing with recognition.**
   Zipping sorted incumbents `g_(1), g_(2), ...` against challengers `c_(1), c_(2), ...` once without rematching means that if `g_(1)` is a true low-frequency co-author (`A` high) so `A(c_(1)) <= A(g_(1))` rightly protects `g_(1)`, challenger `c_(1)` is discarded rather than tested against a hallucinated slot `g_(2)` (`A(g_(2)) < 0`); symmetrically, if `c_(1)` is a wrong clone vetoed by `A`, incumbent `g_(1)` is never tested against valid challenger `c_(2)`.

5. **Structural blindness to Greedy abstention (`63.8%–82.7%` of papers on two models) and `1/K` singletons.**
   Every rule in `d5d3c360` preserves `|S_i| = |G_i|` (and reverts `35` reparsed length changes via `guard_fallback`). While harmless on `qwen3-32b` (`0.6%` empty Greedy), that design recovers **`0` authors** on `63.8%` of `olmo-3.1-32b` papers (`78.4%` cold) and `82.7%` of `llama-3.1-8b` papers (`95.0%` cold), where `597` and `1,283` true authors already sit inside the `K = 8` forced pools, and leaves the `53%–79%` singleton-only ceiling unaddressed.

---

## 6. Recommended Cross-Task Scheme and Falsifiable Protocol

### 6.1 Explicit Decision Rule (`Zero Tuned Hyperparameters`)

Given a question or paper `i`, Greedy output `G_i` (parsed into normalized single answer `g` on single-answer QA, or deduplicated ordered author list `[g_1, ..., g_L]` via `read_names` on multi-author QA, with no spelling merging), merged candidate pool `O_i` where each option `o` has generation count `c(o) >= 1` and stored binary Yes/No log-odds `A(o) = l_yes(o) - l_no(o)`:

1. **Case 1 — Non-empty Greedy (`|G_i| >= 1`) [`Fact / Verified Baseline: Strict-Frequency Veto`]:**
   - **Single-answer QA (PopQA):** Let `o*` be the top-frequency option in `O_i` (ties broken by canonical option index). If `g` is comparable (`|G_i| == 1` and `g in O_i`), output `o*` **if and only if** `c(o*) > c(g)` **and** `A(o*) > A(g)`; otherwise retain `G_i`.
   - **Multi-author QA (Paper Author):** Sort in-pool Greedy slots `[g_idx]` by `(c(g) asc, -option_id)` and non-Greedy pool options by `(-c(o), option_id)`. For each paired `(g, o)` while `c(o) > c(g)`, replace `g` with `o` **if and only if** `A(o) > A(g)`; retain all other Greedy slots unchanged. *(Clean CPU ablation to test on `tune` `1,833` before freezing code [`Proposed, not run`]: adaptive bipartite rematching among remaining slots with `c(o) > c(g)` and `A(o) > A(g)` vs. one-pass zipping.)*
   - **Do NOT add any unary-`A` tie-breaker (`c(o) == c(g)`), fixed log-odds margin (`+6`, `+10`), or `A(g) < 0` self-rejection override on non-empty Greedy slots.**

2. **Case 2 — Empty / Abstaining Greedy (`|G_i| == 0`) [`Proposed, not run — Abstention Fallback`]:**
   - Treat empty Greedy as having virtual baseline `c_0 = 1` (requiring strict repeat support across branches) and neutral log-odds `A_0 = 0.0`.
   - **Single-answer QA:** If `G_i` is empty, select `o* = argmax_{o in O_i} (c(o), A(o), -option_id)` **if and only if** `c(o*) >= 2` **and** `A(o*) > 0.0`; else remain empty.
   - **Multi-author QA:** If `read_names(greedy_text, greedy_finish)` is empty, output in `(-c(o), -A(o), option_id)` order all options `o in O_i` satisfying **`c(o) >= 2` and `A(o) > 0.0`**; if none qualify, output `"none"`.

### 6.2 Pre-Registered Falsification Criteria

1. **Test 1 — `A`-Free Global Edit-Budget Control (`CPU-only, test on `tune` `1,833` across `qwen3-32b`, `qwen2.5-72b`, `llama-3.3-70b`):**
   Compare `veto` against a standalone global frequency-gap rule `c(o) - c(g) >= delta_c` (sweeping integer `delta_c in {1, 2, 3, ...}` without reading `A` to bracket `veto`'s total edit count). **Falsification criterion:** If at matched *global* edit count (without `A`'s per-paper stopping oracle `m_i`), `veto`'s `block_id` paired `95%` bootstrap CI on Project Recall includes `<= 0` across both `qwen3-32b` and `qwen2.5-72b`, then unary `A` contributes no recognition value beyond global conservatism and should be replaced by `c(o) - c(g) >= delta_c`.

2. **Test 2 — Empty-Greedy Abstention Fallback (`Test on `olmo-3.1-32b` and `llama-3.1-8b` `tune` `1,833` once `K=8` binary `A` scores exist):**
   Compare Case 1+2 against Case 1 alone (`veto`) and against `c(o) >= 2` without `A(o) > 0`. **Falsification criterion:** Reject Case 2 if `dRecall_pp` on `tune` (`1,833` papers, `2,000` `block_id` resamples) is `<= 0` (hallucinated `H` outweighs recovered `M` on abstained papers) or if `A(o) > 0` fails to beat `c(o) >= 2` alone.

3. **Test 3 — Necessary Condition Before Any New Singleton (`1/K`) Experiment (`Kill Gate`):**
   Do **not** run full-scale GPU sweeps for singleton recovery using uncontrasted unary `A`. If the team chooses to pursue the `53%–79%` singleton ceiling, run **one** `tune`-only diagnostic (`1,833` papers + `all-unique` `K=8` PopQA slice on `qwen3-32b` and `llama-3.3-70b`) testing a single deterministic same-topic fact-swapped contrast `Delta_A(o) = A(o | q) - A(o | q_swap)` (where `q_swap` substitutes a deterministically paired title/entity from the same field/relation). **Kill criterion:** Abandon singleton recovery permanently for this paper if `veto + (c(o) == c(g) == 1 and Delta_A(o) - Delta_A(g) >= tau_tune_cv)` fails to achieve a positive `95%` paired bootstrap CI lower bound over `veto` on **both** `qwen3-32b` and `llama-3.3-70b`, or degrades `cold` (`s_pop < 100` / `<= 32` citations) net score.

# Coordinator's draft synthesis for the user (2026-11-01), to be challenged

The user asked three questions, each from two angles: (A) the current paper story (course report), (B) a possible new paper.
Q1: what is the most valuable next step for CAA? Q2: is BiPO very worth doing? Q3: what should our own method finally be?
This draft was written by the coordinator alone from documents; no session and no Codex was consulted. Your job: check it
against your own data and design, and disagree where it is wrong. Sources read: the results deck "Capstone-Research result"
(28 slides: Hana 1-12, Minyan 13-18, Zhiqi 19-28), docs/discussions/codex/design/2026-10-26_*, docs/discussions/bipo/notes.md,
zhiqi-progress's report, new-method's, bipo's and gen-select's latest replies.

## Evidence as the coordinator reads it
- CAA (v3): tune L24 2x mean vector +4.2 true authors per 100 known papers; test +0.48 (CI -0.58 to +1.52); 46 of the 49
  rescued test papers are also rescued by a random direction; at L24+ all aggregations cos 0.99-1.00.
- J-Lens (Zhiqi, their claim): paper-specific author info from ~L50, steepest L57-L61; no target head start in middle layers;
  patching name positions at L48-L56 recovers 61-85%, L24 post-title patching 8%, the ":" alone 0.5% at L32.
- Minyan (sampling, slides 13-18): 42% of known papers have a true author in 50 samples that the default answer misses;
  names in >= 3 of 20 samples +8.0 per 100 known test papers at CoT's compute, invented 529 -> 167; counting AUC 0.74,
  P(True) 0.61, top-4 + none choice +3.0 pts over most frequent.
- Gold-free discrimination: per-token name probability AUC 0.82 (gen-select, T0.7, 30 samples); E6 post-name state 0.84,
  pre-name 0.685 vs list-position baseline 0.728.
- Reading: the model cannot say a name before writing it but recognises true vs made-up after writing; true authors are
  often in its own samples. The failure is selection, not storage; a static direction carries recognition confidence, not
  names. (Inferred.)

## Draft answers
Q1 CAA: run the matched-relative-dose CAA-A (push = 2.5/5/10/20% of the hidden-state norm at L16, 24, 40, 48, 52, 56; mean
vector + controls; tune known papers) and stop the H200 full grid. Reason: the one rebuttal our negative result cannot
answer is "wrong layer / too strong" (2x natural norm = 0.12% of the state at L16, 15% at L24, 125% at L48; L48-L60 were
never pushed gently). Also: rerun Minyan's selection on split v3's 566 known tune papers so CAA and selection share papers.
Q2 BiPO: worth doing as a bounded experiment (promised in the proposal; tests "averaging is the problem" vs "any static
direction fails"), not as the core: it is still one static vector, and J-Lens/E6 say the useful information is
paper-specific and late, so expect build gains and test failure (memorisation risk). Novel twist only if pairs come from the
model's own best/worst samples chosen gold-free (close to ScPO/STaR, novelty unchecked). Open: sum vs per-token list log p.
Q3 Method: generate -> gold-free verify -> amortise into one pass. The verifier: Codex's relation-specific contrast
R = C(s,r,a) - gamma * mean_k C(b_k,r,a), C = reverse-relation likelihood or recognition score. For a new paper it must beat
counting and token probability on hard negatives (real but misattributed researchers) and ideally be amortised (e.g. BiPO or
a controller trained on self-selected pairs); the bar is +8.0 per 100 at equal compute. First step: new-method's exploratory
read comparing gold-free scores on the same build/tune papers using existing samples (n70, the temperature sweep). If nothing
beats counting: the paper is an analysis paper (why static steering fails + J-Lens). Not recommended as the main line:
the advisor's dynamic steering (a ~5-paper average already has cos 0.96 with the static mean) and ITI as a pre-name push.

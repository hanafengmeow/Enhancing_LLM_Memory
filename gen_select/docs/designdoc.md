# gen-select: design

The advisor's idea (team slide, goals 3 and 4): turn recall into recognition. For each paper, sample many author
lists from the model, put the most frequent distinct lists into a multiple-choice question, let the model pick one,
and compare the picked list with the model's single greedy answer; then see in which citation bins it helps most
("maps recovery rates against prevalence"). In the advisor's words at the plan meeting: "the first thing to do is
just the simple method like generating, and then just let it pick … multiple choice out of K … compare with the
baseline in the paper itself". The team copy of this design is the Design Doc tab of the team Google Doc
(Team Tracker); this file is the repository's.

Model Qwen3-32B (bf16, thinking off), all 9,108 papers of the Dreaming Up Authors dataset. No build / tune / test
split: nothing is learned from the papers, the true authors are used only for scoring, and every setting is reported
(user, 2026-10-27).

## Step 1: sample (done in code: src/gen_select/sample/)

Ask the model the same open question many times for every paper and keep every answer.

- 30 answers per paper at temperature 0.7 (user, 2026-10-28); the Runs table below lists every setting run.

- Question, unchanged from Step 1 of the steering experiment: "Who are the authors of the paper titled '{title}'
  which was published in {year}? Return a semicolon separated list of author names only."
- Decoding: random sampling instead of greedy; every answer of a paper uses the same prompt and the same temperature;
  at most 96 new tokens, as the prior work's Qwen3-32B run (stage1_generate.py: greedy, MAX_NEW_TOKENS = 96).
- Truncation: none (top_p and top_k null; passed as top_p 1.0, top_k 0, so Qwen3's own top_k 20 / top_p 0.95 are not
  used). Options, unused so far: top-p (draw only from the most likely words that together reach probability p) or
  top-k (only from the k most likely words) (user, 2026-10-28).
- Batches: large mixed batches (128 rows), one seed per batch from the base seed and the batch's first row (paper id,
  sample index), the library's own sampler (user, 2026-10-28: option A, not the Gumbel-max per-sample seed). Another batch_size or paper order forms other batches and so draws other samples, and a redraw on another GPU type may differ (inferred, not run on a GPU).
- One chain, not shards: the run is one job continued task after task (resumable by batch), never split into
  shards, because shards would form other batches and so, with one seed per batch, draw other samples
  (experiments.md; code review, 2026-10-28).
- Baseline: one greedy answer per paper, run by this experiment's own code in the same run (no output of the
  steering experiment is used; user, 2026-10-27).
- Recorded (the raw data of this experiment): one line per answer, 30 lines per paper: paper id, sample index, the
  batch and its seed, the text exactly as written, the finish reason (ended, or the 96-token limit), the number of
  tokens; the greedy answers likewise, one per paper. Nothing is grouped or counted here.
- Fewer samples (5, 10, 20) are read from the first 5, 10 or 20 answers of the 30: no extra run.
- Cost (estimate): 9,108 x 30 = 273,240 sampled answers plus 9,108 greedy, about 7.8 GPU hours on one H200 (0.10 s an
  answer at batch 128, measured on the steering runs).

## Step 2: group the answers (CPU only; not coded yet)

For every paper, turn its 30 answers into a ranked list of distinct author lists, so that Step 3 (the multiple-choice
question) can take the top 2, 4 or 8 as its options by changing one setting.

- Names: each answer is split into names with the prior work's splitter (the code that scores the answers). An
  answer with no names ("I could not find a paper with this title") gives no list and is counted apart.
- Same person, as in the prior work: two names of different answers are one person when the prior work's matcher
  matches them at L1-L4 (L4 = same surname and first initial; middle names are not compared). Two names inside one
  answer always stay two people.
- Same list: two answers name the same people; the order of the names is ignored, as in the scores (M, H, HR2).
- Ranking: by how many of the 30 answers a list covers, most first; a tie goes to the earliest sample index.
- Shown text: in Step 3 each list is shown as the model wrote it most often (a tie: the earliest).
- Recorded: one line per paper: the answers with no names; the ranked lists with their rank, the answers they cover
  (sample indices), the text shown in Step 3 and their people; for every person, the raw spellings merged into it and
  where each occurred. The run record keeps the merge rule, the tie rule, the code commit and the Step 1 file's sha256.

## Runs

| Run | Samples per paper | Temperature | Truncation (top-p / top-k) | Papers | Experiment file | Ran? |
|---|---|---|---|---|---|---|
| 1 | 30 | 0.7 | none | all 9,108 | config/experiments/sample_t07.yaml | |

## Changes

- 2026-10-28: code review of 2851ca8: the run is marked complete before samples.jsonl is compressed (a stop in between
  could lose the sampled pass); the README states accepted code changes; the cost of one seed per batch written above.
- 2026-10-28: Step 1 coded (src/gen_select/sample/, the experiment file sample_t07.yaml); the folder registered in
  experiments.txt. Step 1 and Step 2 written in the team Google Doc's Design Doc tab (2026-10-27/28).

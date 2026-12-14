# popqa: the forced-starts and generate-then-select methods on single-answer fact questions

Session popqa-port. Written 2026-12-09 from the discussion with the user of 2026-12-07 to 2026-12-09. The data facts
are in docs/discussions/popqa/dataset_facts.md; every number about the data below comes from there or from a count
named next to it. Each item is marked **decided** (the user's words or a choice she made, with the date), **proposed**
(by popqa-port, not yet confirmed by the user) or **open** (her choice is needed; listed again under "Open").

Words used below: *starts* is short for starts_choice's method (32 forced answer starts); a *candidate* is one
answer the model wrote to the plain question; an *option* is one distinct answer shown back to the model in the choice
question; the *direct answer* (greedy) is the model's reply to the plain question when it always takes its most likely
next token; the *answer channel* scores the short answer itself (the direct answer as the judge read it, the option the
method chose), the *text channel* the reply as written (section evaluate).

## Goal

Both methods were built on paper authorship: starts_choice (32 forced answer starts, then the model picks among its
own answers) and gen_select (many sampled answers, then the model picks among them). This experiment runs them on
questions whose answer is one short fact ("What is John Finlay's occupation?" -> politician), so that what they do on
authorship can be checked on another kind of fact (**decided**, user, 2026-12-07: every experiment should also run on
PopQA; the brief came from the coordinating session on the user's behalf). Its code is separate from the
authorship experiments, which are not changed (**decided**, user, 2026-12-09: the code they share is copied into
popqa/, chosen over moving it into the core).

The question: on these questions, does the answer the method returns match the gold answer more often than the
model's own direct answer? All questions are run; which subjects count as rare is chosen when the results are read
(user, 2026-12-08: "先把结果全部跑出来 ... 统计的时候再说"). What would count against the method (**proposed**, in
the weakest form; no threshold is fixed before the data): per source, the method's accuracy minus the direct
answer's, on the answer channel's score (Mallen's rule, the only score since 2026-12-14; below), has an interval
holding 0 or below 0.

Worked example (invented for illustration, not a run): "What is X's occupation?" The model's 32 candidates give three
distinct answers: politician, lawyer, journalist. The model is shown them on one line, "politician; lawyer;
journalist", in 3 orders (3 options give 3 rotations), and writes "journalist" twice and "lawyer" once. The method's
score for the question is the mean of the three written answers' scores; the direct answer's is the score of the
model's greedy reply to the plain question.

## The questions (decided)

| Source | File (popqa/data/inputs/) | Asked | Id of a question |
|---|---|---|---|
| PopQA (Mallen et al. 2023) | test.tsv | all 14,267 rows (user, 2026-12-08) | `popqa:<id>` |
| LongTailQA's PopQA part | DisambPopQA.csv | the 460 rows whose question text differs from PopQA's, in addition to the originals, never instead (user, 2026-12-09: "加") | `popqa-disamb:<id>` |
| LongTailQA's EntityQuestions part | DisambEntityQA.csv | all 2,882 rows (user, 2026-12-09) | `entityqa:<row>` (row = 1-based place in the file; the file has no id) |
| LongTailQA's WITQA part | DisambWITQA.csv | all 2,256 rows (user, 2026-12-09) | `witqa:<row>` |

19,865 questions with 18,647 distinct texts. Each distinct text is asked once (**proposed**): its answers, options and
choices belong to every question with that text, keyed by its *text id* (the qid of its first question) in every
step, so identical prompts never get answers that differ only by batching. Every question is still scored.

The four files are copied unchanged into popqa/data/inputs/ with manifest.csv (file, source URL, sha256), in git, and
backed up to the Hugging Face dataset like every experiment's data/; the cluster job reads the clone's copy, checked
by its sha256 (**decided**, user, 2026-12-09).

One reader (popqa/src/popqa/common/questions.py) turns every row of the four files into one question row:

| Field | What | From |
|---|---|---|
| qid | the id above, unique over the 19,865 | |
| source | popqa, popqa-disamb, entityqa, witqa | |
| question | the question text exactly as in the file | `question` |
| relation | the relation's name | PopQA `prop`, EntityQA `relation_name`, WITQA `predicate_label` |
| subject | the subject's name | PopQA `subj`, EntityQA `subject`, WITQA `subject_label` |
| subject_key | the subject's Wikidata id (Q...) | PopQA `s_uri` without its URL prefix, EntityQA `wikidata_id`, WITQA `subject` |
| s_pop | monthly page views of the subject; null where the file has none (EntityQA, WITQA) | PopQA `s_pop` |
| answers | the gold strings, as written | PopQA / WITQA `possible_answers` (a JSON list, parsed), EntityQA `[answer]` |

The files are read with the csv module (test.tsv with a tab delimiter: its list cells are quoted with doubled
quotes). A step that asks the model reads the *method view* only (qid, source, question); only evaluate reads the
answers. Refused when read: a file whose sha256 is not the manifest's; a header other than the file's columns; a row
count other than 14,267 / 1,399 (460 of them rewritten) / 2,882 / 2,256; a row with another number of cells; an id
or qid twice; an answer list that does not parse, is not a list of strings, or has no non-empty string; a non-integer
s_pop; a PopQA s_uri that is not a Wikidata entity URL; a DisambPopQA id that is not a PopQA id, or a DisambPopQA row whose other columns differ from PopQA's row.
Kept as written, for evaluate: the 3 PopQA rows with an empty subject, the 26 WITQA rows whose answer list holds an
empty string, repeated question texts with different gold answers.

## Steps

| Step | Where | Reads | Writes (one row per text id, or per text id and sample) |
|---|---|---|---|
| greedy | GPU | the distinct texts | the direct answer: text, tokens, finish reason, forward score |
| answer | GPU | the distinct texts | 32 candidates: the 32 most likely distinct first answer tokens, each forced and continued greedily; each with its tokens, finish reason, start and forward score |
| sample | GPU | the distinct texts | `n_samples` sampled answers at one temperature, with the log p of every token |
| judge | API | the answer run's candidates and the direct answers, each with its question, never the gold answers | per text a label and the answer(s) it gives |
| merge | CPU | the judge's answers (starts) or the sampled texts (gen_select) | per text id its options and the candidates behind each |
| choose | GPU | the options | per text id and order the text the model wrote, raw, with the log p of its tokens |
| evaluate | CPU | every run above and the gold answers | scores and tables |

Every GPU step writes its rows batch by batch and continues where it stopped (shared_core
common.answer_runs.batches: a batch counts once all its rows are written; a cut-off batch is answered again), runs as
shards (`--shard K/N`, text ids K, K+N, ...), and takes `--accept-code-change`. A later step reads all the shards of a
run by its tag and refuses a set that does not cover every text id once. Nothing after evaluate uses the GPU.

The model of every GPU step: Qwen3-32B, thinking off (**decided**: the user was told so on 2026-12-09 and did not
object; another model is one experiment file).

### The prompt test (2026-12-09)
The first smoke runs (answer/2026-12-09_qwen3-32b_starts-all-smoke200, greedy/2026-12-09_qwen3-32b_greedy-all-smoke200,
200 texts, the "Answer briefly" prompt below) wrote sentences more than bare answers: the forced-start candidates have
a median of 15 tokens, and a simple rule finds a bare answer in 35% of the 6,400, a refusal in 6%, and leaves 59%
(sentences with the answer inside, e.g. "Charles Pergler was born in Vienna, Austria."). The user: try the original
authors' prompt, our ELM open-question prompt and a combined one, on the same 200 texts with the greedy step
(config/experiments/greedy_prompt_{elm,mallen,combined}.yaml, jobs greedy_prompt_*_smoke.job), and keep the one whose
replies are most often the answer alone. The prompt is a setting of every GPU step (`prompt`, a file of
config/prompts/, recorded with its sha256):

| File | What |
|---|---|
| open_question.json | the first smoke runs: system "You are a knowledgeable assistant. Answer factually and concisely.", user "<question> Answer briefly." |
| open_question_elm.json | the ELM open question (core/config/prompts/open_question.json) with "the answer" for the author list: system "You are a knowledgeable assistant. Answer factually and concisely. Return the answer only, with no additional text.", user "<question> Return the answer only, with no additional text." |
| open_question_mallen.json | Mallen et al.'s prompt: "Q: <question> A: <answer>" examples joined by a blank line, one per PopQA relation other than the question's own (15 of 16), then "Q: <question> A:"; no system message. The 16 examples are fixed PopQA rows (one per relation, outside the smoke set; Mallen draws them anew per question), so their own 16 questions are not clean if it is chosen |
| open_question_combined.json | the ELM system message, "Return the answer only, with no additional text." first in the user message, then the Mallen examples and question |
| open_question_combined_outside.json | the combined prompt with its 16 PopQA examples replaced by 16 well-known facts from outside the data, one per relation (Moby-Dick's author, Bavaria's capital, ...), none of them a question of the four files |

Result on the 200 smoke texts (greedy, Qwen3-32B; a reply "the answer alone" = at most 6 words, no second sentence, no
refusal phrase): open_question.json 10% the answer alone (median 17 tokens), ELM 40% (12), Mallen 43% (15),
combined 92% (3); the share correct under Mallen's rule was 26-28% for all four (a check that no prompt hurts
correctness on 200 texts, not a result). The user chose the combined prompt with outside examples (option B,
2026-12-09), checked on the same 200 texts (greedy/2026-12-09_qwen3-32b_greedy-prompt-combined-outside-smoke200):
92% the answer alone, median 3 tokens, 24% correct under Mallen's rule (28% with the PopQA examples; of the 22
questions where the two differ, most differ in the answer's wording, e.g. "United States" against EntityQA's one
gold string "United States of America", which the PopQA examples' wording taught). **Decided** (user, 2026-12-09):
every GPU step's full run asks open_question_combined_outside.json, with max_new_tokens 96, run directly without a
new smoke run; jobs popqa/jobs/<step>_s<K>of<N>.job (greedy 4 shards, answer 20, each sampling temperature 20).

The four sampling smoke runs (2026-12-09) were asked with open_question.json: kept for their speed only, their answers
are not used (user, 2026-12-09: "跑完看下也可以 没用就标注不要用").

### The open question (decided: user, 2026-12-09, option B of the prompt test above)
Every full GPU run (greedy, answer, sample) asks config/prompts/open_question_combined_outside.json, in the model's
chat template, thinking off, one turn: the system message "You are a knowledgeable assistant. Answer factually and
concisely. Return the answer only, with no additional text."; the user message "Return the answer only, with no
additional text.", a blank line, 15 examples "Q: <question> A: <answer>" (16 facts from outside the data, one per
PopQA relation, the question's own relation left out, in an order fixed by its text id), and "Q: <question> A:".
Tested byte for byte for one question (tests/common/test_prompt.py). The first smoke runs asked open_question.json
("<question> Answer briefly."; the user had asked for an instruction to answer briefly).

Two properties of the full runs, recorded, not changed while they run (code review, 2026-12-09):
- The left-out example is found by the exact relation name. EntityQA's relation names are capitalised ("Occupation",
  "Country"), so none matches and one example is dropped by the text id instead: 1,044 of EntityQA's 2,877 texts are
  shown their own relation's example (entityqa:1444, an occupation question, sees "What is Marie Curie's
  occupation? A: physicist"). PopQA's and WITQA's lower-case names match. Whether later runs change this is the
  user's call.
- 16 texts are shown an example whose answer is one of their gold strings (by this session's count; the review
  counted 17), e.g. "Who was the producer of Vertigo?" with the example "Who was the director of Psycho? A: Alfred
  Hitchcock". evaluate can list them apart.

`max_new_tokens` 96 for every step that asks the open question (greedy, answer, sample; the choose step's limit is
per question, below) (decided: user, 2026-12-09, after the first smoke runs: 18% of the forced-start
candidates of the old prompt ran past 32 tokens, 2% reached 96). A batch runs until its longest row stops, so one
rambling answer sets a batch's time. Smoke runs take 200 texts in turn from every (source, relation) group (85 groups:
PopQA 16, its rewritten part 14, EntityQA 23, WITQA 32), so every kind of question is in them.

### greedy (GPU; decided: the user was told on 2026-12-09 that one direct answer per question is run as the baseline)
One greedy reply per text id with the decoding arguments of the copied continuation (`GREEDY`: no sampling,
repetition_penalty 1.0, whatever the model's generation_config holds), and its forward score (the log p of each
token of the reply and of the end-of-turn token after the open question, read by one forward pass). The answer run's
candidate 0 is the same answer up to batching (its start is the most likely first token unless that is a stop,
special or white-space token: `start.rank` 1); evaluate reports how often the two differ.

### answer (GPU)
starts_choice's forced starts, copied and unchanged in what they compute: k = 32 distinct first tokens (text stripped,
lower case), stop and special tokens left out; each forced and continued greedily to `max_new_tokens` in all. Every
candidate's forward score is read over the token ids the model wrote (the forced start and its continuation), not
over its text tokenized again as starts_choice does: "P" + "aris" written is scored as those 2 tokens, where
starts_choice would score the 1 token "Paris" (**decided**, user, 2026-12-09; found by code-review). The score is the
probability of what the model generated; it cannot be compared token for token with starts_choice's. Recorded raw per candidate: text, token ids, finish reason, start (token, text, log p,
rank), forward score with every token's log p.

### sample (GPU; decided: user, 2026-12-09, "4 个温度全跑")
gen_select's sampler, copied and unchanged in what it computes (one seed per batch, `model.generate(do_sample=True)`,
no top-p / top-k cut, the log p of every token under the model's own distribution): 100 samples per text at each of
0.7, 1.0, 1.3 and 1.6, as authorship, a run per temperature with its own base seed (107, 110, 113, 116 as authorship).
That is 1,864,700 answers per temperature, about 2 times authorship's 910,800 (22-25 H200 hours each with answers up
to 96 tokens). The user was told about 7.5 million short answers; the cost per temperature depends on
`max_new_tokens` (above) and is measured on the smoke run before the full runs (estimate: up to about 45-50 H200
hours per temperature if most batches still run to 96 tokens).

### judge (first design, superseded on 2026-12-09)
Not what runs: the user first chose a hosted model through OpenRouter provisionally (the user, 2026-12-09: "use the API
first ... provisional"), then the same day rules and Claude subagents (section "The subagent review and the non-English
rule"). The first design is kept below because the rules, the copy check and the labels come from it.
The candidates of the answer run are labelled by a hosted model through OpenRouter, one request per text id, its 32
texts in order, with the question (so an answer can be taken out of a sentence) and never the gold answers. The
direct answers are judged too (**proposed**: the answer channel of evaluate needs the direct answer's own answer; 1
more text per text id). gen_select's sampled answers are not judged (**proposed**: the user was told on 2026-12-08
that gen_select has no such step and did not object). Labels (**proposed**):

| Label | Meaning | The judge returns |
|---|---|---|
| answer | an answer and nothing else (a name, a place, a word, a short phrase; it may be cut off) | nothing: the text is the answer |
| answer_plus_text | one answer with other words ("The capital is Reidsville.") | the answer, copied from the text |
| several | more than one different answer ("politician; lawyer") | each answer, copied from the text, in order (new: authorship has no such label) |
| no_answer | no answer: does not know, cannot answer, asks for more, talks about something else | nothing |
| broken | gibberish or a repetition with no answer | nothing |

A refusal phrase in a text that looks like a title (at most 8 words, no final full stop, the first word and every word
but small ones such as "to", "of", "the" capitalised: "Can't Tell Me Nothing", "I Don't Know") is left unsure, for the
model. The rules' recorded answer is the text as written (a leading "A:" and a final full stop off); the refusal checks read
a folded copy (curly quotes straight, dashes "-"), so "Côte d’Ivoire" stays as written. As authorship's judge does
for names_plus_text, the judge copies answers out of a sentence. A copied answer is kept
only when it occurs in its text as whole words after both are put in merge's normal form (below), so the judge cannot
put in a fact the model did not write ("Iran" is not taken from "Iranian"); a copied answer that does not occur is
dropped and counted, never re-asked (one stubborn answer would otherwise stop the paid run). A text the judge never
answers within `max_attempts` is written as unjudged; the question is then left out of both arms of the comparison
and counted, never scored as a loss for the method. An answer that does not
parse, or does not label every text once, is asked again, at most `max_attempts` times, and never written with a
guessed label. As in starts_choice: batch mode at the batch price, every answer received written at once, a paid run
only on the user's word. The step reads its texts through one function, so a rule can replace the judge later
without touching merge (user, 2026-12-09).

Cost (estimate): 18,647 x 33 texts = 615,351 texts, about 2.1 times authorship's 291,456 (33.6 USD), so about 70 USD,
more if many answers are answer_plus_text (each returns its answer). The user approved the API at the earlier
estimate of about 50 USD (PopQA alone); EntityQA, WITQA and the direct answers were added since. The OpenRouter key's
limit of 100 USD stopped the 72B judge run several times (commit cf3371eb), so the run is sent in parts.

### merge (CPU; proposed)
- starts: a text id's options are the answers its candidates give (answer: the text; answer_plus_text and several:
  the answers the judge copied; no_answer and broken give none).
- Three groups of starts (decided: the user, 2026-12-14, as starts_choice has them on authorship): the options from
  every candidate (32 starts; merge starts-all2), from the first 16 and from the first 8 (the starts with the 16 / 8
  most likely first tokens; candidate 0 is the greedy start): `first_candidates` in the experiment file
  (merge_starts_first16.yaml, merge_starts_first8.yaml). The same answer and judge runs; only merge, choose and
  evaluate run per group (choose_starts_first*.yaml, 10 shards each; evaluate_starts_first*.yaml).
- gen_select: the options are the sampled texts themselves; a text with no answer ("I don't know") would become an
  option. **Open**: no filter, or a free rule (refusal phrases); every distinct text or the top k, ranked by how many
  samples wrote it or by its probability (the user was told on 2026-12-08 that the ranking by count and by probability
  stays); and one choice run per temperature (4) or one over the samples of all temperatures.
- Two answers are one option when they are equal after (common/normal.py): Unicode NFKC, lower case, curly quotes
  and dashes folded, every leading character that is not a letter or digit removed, a leading "the", "a" or "an"
  written as a word removed when the next word, once cleaned, has two or more characters ("A J Quinnell" keeps its
  initial; "the U.S." = "U.S."; "The A-Team" keeps "the", "A-Team" has no article), apostrophes and full stops removed (but a full stop
  between digits kept: "3.5"), "+" and "#" kept ("C++", "C#" and "C" stay apart), other punctuation made a space,
  white space collapsed. The gold answers are never used
  (the method stays free of the answer). An option is shown as the spelling most of its candidates wrote (a tie: the
  first in candidate order), its white space collapsed to single spaces and a "; " inside it written ", " (nothing
  else changed: a final "." stays, "Warner Bros."). Recorded per option: its candidates and every spelling.

### choose (GPU; decided: user, 2026-12-09: no numbers, one line, "; ", one answer, the order shuffled)
A text id with 2 or more options is asked once per order; with 1 option that option is the method's answer and no
question is asked; with none, the method has no answer (counted, scored wrong; proposed). The options are put in a
seeded order of the text id (sha256 of seed, text id, option) and its rotations by 1/n_orders of the list each
(shared_core numbered.shifts: with 32 options and 8 orders, shifts 0, 4, 8, ..., 28, so every option stands once in
each eighth): n_orders orders when there are that many options or more, else one order per option (2 options: 2
orders). n_orders was 4 (the user was told "ask 4 times"); the smoke run of 2026-12-09 (choose/2026-12-09_qwen3-32b_
starts-all.shard1of93, 201 texts, 4 orders) put half the picks in the first quarter of the line and gave one pick in
all 4 orders for only 55 of 201 texts, so the full run asks 8 orders (the user, 2026-12-09). The full run's shards were submitted with
0f06b66b's code, whose choose README text still says "order 0 .. up to 3" and "in up to 4 orders" (fixed in the code
for later runs, and in choose_starts_all.yaml's description line in a later commit: 0f7a5bda left that line until
the run ended, giving as its reason that a resumed shard checks its experiment file; that reason was wrong (the code
review of 0f7a5bda): a resume compares the settings (description left out) and refuses on any change to a
row-changing file since the run's commit (every popqa/config file counts); the retries run 0f06b66b's snapshot, and
main already differs from it in choose .py files, so editing this line changes nothing for the running shards); their rows hold orders 0..7 (n_orders 8 in their settings). Whether their READMEs are corrected after
the run is the user's call. 0f06b66b's message counts 22 job-spec test failures; at 0706d7f5 itself there were 2
(the spec list and the missing limit), the 20 others came with 0f06b66b's own specs. Written on one line separated by "; ", without numbers. One user
message, thinking off, greedy; `max_new_tokens` per text = the token count of its longest option plus a margin
(proposed: a copied option must never be cut, and gen_select's options can be whole sampled sentences):

    You are a knowledgeable assistant. Your task is to answer a question by choosing from candidate answers. You
    will be given a question and candidate answers separated by semicolons (;). The candidates are in random order:
    the position of a candidate says nothing about whether it is correct.

    - Write the one candidate you are sure is the correct answer, as it is written in the list.
    - If you are sure of none of them, write "none".
    - Do not add any explanation, notes, or extra content.

    Here are some examples:

    Question: Who wrote the novel Moby-Dick?
    Candidate answers: Nathaniel Hawthorne; Herman Melville; Mark Twain
    Answer: Herman Melville

    Question: What is the largest ocean on Earth?
    Candidate answers: Atlantic Ocean; Indian Ocean; Pacific Ocean; Arctic Ocean
    Answer: Pacific Ocean

    Now, answer the following question:
    Question: <question>
    Candidate answers: <option>; <option>; ...
    Answer:

(**Decided**, user, 2026-12-09: this text, config/prompts/choose_answer.txt, after she asked that the model may write
"none" when unsure and to follow the new-method session's names prompt: two examples from outside the data, none
of them a question of the four files.) Recorded raw per text id and order: the options in the order
shown, the written text, its token ids and log p, finish reason. Which option the text names is read in evaluate:
first a leading "Answer:" is taken off (the prompt's last word, repeated in 281 of the smoke run's 804 replies); then
the option equal to it after the merge's normalisation; else the one option it holds as whole words, recorded as a fallback (a text holding two options is several, even when one holds the other: "Georgia, not
Georgia Tech"; the rule that preferred the wider one, 094ad878, changed nothing on the smoke run and was dropped after
the code review of ba142b50); a text naming
none or several is kept as written and counted (the smoke run read this way: 721 exact, 81 "none", 1 several, 1
other); in the answer channel it is
wrong (the method selects, it does not answer anew), and the text channel is reported with and without such replies.

How many options a question may show (**open**): starts shows every option (up to 32, more when several splits
answers). On authorship, with 11 to 32 numbered options, the choice followed the position more than the content
(starts_choice designdoc, Runs); the unnumbered list may or may not avoid that, and evaluate measures it (below).

### evaluate (CPU; changes at any time without the GPU, user, 2026-12-09)
Two channels, both reported (proposed: a full sentence collects chance matches a short option does not):
- the **text** channel: the direct reply as written against the method's written choice text (gen_select: the only
  channel, since its options are not judged);
- the **answer** channel (starts only): the direct answer's judged answers against the option the method's text
  names. On main the direct answer counts when any of its judged answers holds a gold (decided, the user,
  2026-12-09: "one score as the prior work's", which scores the whole reply; 54 of 19,865 questions have a first
  answer that misses and a later one that holds a gold).
- Also computed at evaluate (the user, 2026-12-09): an order-free selector, the option with the highest forward score
  of its candidates (the answer run's stored log p), as a CPU baseline beside the written choice. Coded
  (evaluate/selector.py): both the whole score (forward_sum, which favours short candidates) and the per-token one
  (forward_mean) are kept, since no decision fixes one; an option takes its best candidate's score, a tie goes to the
  option listed first; answer channel only (it writes no text); summary.csv has one side per selector.

Score (decided: the user, 2026-12-14, "score only as the original authors do"): Mallen et al.'s rule, the only
score. The papers that use PopQA after it keep the same containment rule (Self-RAG, Asai et al. 2024: "whether gold
answers are included in the model generations instead of strictly requiring exact matching"; CRAG and InstructRAG
follow Self-RAG; read from search excerpts of the papers, 2026-12-14); none found uses exact match or an LLM judge on
PopQA, and the open question's prompt does not constrain the reply's form. The strict score of 2026-12-09 (the first
answer only, whole-word matching, short gold strings as the whole answer) and the normalized exact match discussed
with Antigravity on 2026-12-14 were dropped with it; git keeps the code (scoring.py before this change).
- One rule for both sides (code review, 2026-12-09): a refusal of the direct answer and the method's "none" or
  refusal are scored as written (Mallen's substring rule, as the prior work did; the reply "I do not have
  information about this person." scores 1 on 122 questions through a short gold string such as "IN" or "ON", for
  either side). Questions are counted apart when the direct answer is a refusal (counts.csv).
- Main: Mallen et al.'s rule as their code has it: the reply's first line after a leading "\n\n" is dropped; correct
  when some non-empty gold string is in it as written, in lower case or capitalised (dataset_facts.md section 12).
- Gold strings: empty ones are left out (the 26 WITQA rows would accept any reply), and invisible format characters
  (zero-width and direction marks, 16 WITQA strings) are removed; both counted.
- Also reported: the share of refusals, of several-answer replies, of choice texts that name no option, of questions
  whose direct answer differs from the answer run's candidate 0, and the position of the chosen option in the order
  shown, each text's choices counted once however many questions share it (the check the user was promised: does the
  model keep taking the first one?).

Tables: per source (never pooled across sources: EntityQA has one gold string per question), per relation, per s_pop
band (PopQA), LongTailQA's own set (PopQA's 1,399 rows with s_pop < 100: the 939 originals plus the 460 rewritten
rows, so the numbers compare with that paper), and the 460 rewritten questions against their originals, question by
question. Intervals: paired bootstrap (shared_core.stats.paired) over blocks = connected groups of questions sharing
a subject or a question text (585 PopQA texts belong to different subjects).

## Code (structure.md section 6)

The folder popqa/ at the repository root, registered in experiments.txt in the commit that creates it (**decided**,
user, 2026-12-09). It imports shared_core and itself only. Steps greedy, answer, sample (written first: the first GPU
runs), then judge, merge, choose, evaluate, each with README.md, pipeline.py, results.py; common/ holds what several
steps share.

Copied, not moved (**decided**, user, 2026-12-09: copy, so starts_choice and gen_select stay untouched, against
code.md's no-copy rule): popqa/src/popqa/common/decoding.py holds starts_choice's `continue_rows`, `answer_starts`,
`score_spans` (answer/generate.py) and `GREEDY`, `special_ids`, `turn_end_id(s)` (answer/model_profile.py), and
common/sampling.py gen_select's sample/sampling.py, each unchanged in what it computes and naming the commit it was
copied from; the tests of the copied code are copied with it. Later choose's answer-with-log-p the same way. popqa writes its own run plumbing (gen_select's is tied to
papers). Found while planning: starts_choice's choose (`written_answers`) does not pass repetition_penalty 1.0, so
with Qwen2.5-72B (generation_config 1.05) it would decode with a penalty; reported to the starts_choice session, not
changed here.

Tests (code.md "Tests"; user, 2026-12-09: no empty tests, the data reading must be right or the GPU runs for
nothing): every module has a test file; tests use the tiny random model fixture, no GPU. The question reader is tested
on the real files in popqa/data/inputs/ (counts per source, every qid unique, 18,647 distinct texts, the method view
holds no answers, the 460 rewritten rows found by comparing texts, one known row per source read field by field) and
on broken copies (a changed byte, a missing column, a missing row or cell, a duplicate id, an unparsable answer list,
a DisambPopQA row that differs from PopQA elsewhere than the question): each must be refused. The prompts are tested
byte for byte. Each GPU step is run first on 200 texts (`--limit`, the smoke run, on the user's yes) and its rows
read by hand before the full run.

## The subagent review and the non-English rule (decided: user, 2026-12-09)
The full forced-starts run's candidates were judged by the rules first (judge/2026-12-09_qwen3-32b_starts-all-rules:
547,976 answer, 6,745 no_answer, 41,983 unsure of 596,704). The user chose Claude subagents, not OpenRouter, to read
what the rules cannot settle ("use your subagents as the LLM judge"; "send more agents"): judge/review.py exports
every unsure candidate, and every answer that may hold a label ("occupation: lawyer") or a list ("actor, singer, and
manager"), with its question, in batches of review_batch items to data/cache/review/<tag>/; one subagent per batch
labels each answer, several or no_answer and copies the answers out of the text (config/prompts/review_candidates.txt);
the import keeps a copied answer only when it occurs in the text as whole words, counts the dropped copies and the
items left unresolved, and records the batches' and the instructions' sha256 and the subagents' lines in the run.
The rules gained two forms first (an echoed question "...? A: cartoonist" is read as its answer; "unavailable",
"unspecified", "not applicable" and the like are no answer): judge tag starts-all-rules2.
A verdict's answers are a list per candidate (several answers give several options).
Merge leaves out an answer holding a letter of a script other than Latin (6,583 CJK, 1,297 Cyrillic, 205 Arabic, ...
of the first merge's options; the forced starts reach such tokens far down their 32 places: 1.1% of the candidates,
median place 15, none at place 0), and counts them per text (n_non_english): a format rule, the gold answers never
read; under this rule 50 questions (43 distinct texts) hold a gold string in another script (28 distinct strings),
each beside Latin ones, so none loses all its golds (counted by the code review of 9726f52e). The first merge
(merge/2026-12-09_qwen3-32b_starts-all) stays as it was; the reviewed one is tag starts-all2. Since a verdict's
answers became lists, the judge loader refuses the older shape: the first rules runs (starts-all-rules,
greedy-all-rules) can no longer be read by merge or evaluate and the first merge cannot be rebuilt from them; no
experiment file reads them now (the rules runs read are *-rules2).
The import (code review of 9726f52e): a line whose answers contradict its label is refused (no_answer with answers,
answer with none, several with fewer than two); an answer label with two or more strings is one thing under several
names ("SGP (Singapore)"; 144 lines of the first pass) and each name is kept and counted (answer_with_aliases);
answers of one normal form are kept once; the batch size recorded is the export's, and a different review_batch is
refused.

The audit and the second pass (user, 2026-12-09: "if they differ, widen the range"). A subagent read again 2,000
answers drawn at random (seed 20261209) from the 547,556 candidates starts-all-rules2 labelled answer and the first
pass does not read, without seeing the rules' answers (scratch: data/cache/review/audit-starts-rules2/, not a run).
It agreed with the rules on 1,897 (94.9%). It found several answers in one string on 86 ("Bobbie Wygand and Randal
Kleiser" for the director of Grease: one option holding two names, which the main score would count right if either
is gold), a cleaner wording on 10 ("in Romania", "capital of Egypt", "B: reality television") and no answer on 7
("Answer only:", "None provided"). So a second subagent pass (scope wide, review.py ``WIDE``) reads every rule answer
holding and, or, &, a comma, semicolon, slash, parenthesis or colon, a leading phrase (in, they, capital of, a
single letter, ...) or a refusal word (unknown, none, not, no, answer): 100 of the 103 differences, 54,660 candidates
of starts-all-rules2 (the first pass reads none of them, so the second pass exports the same 54,660). The second
pass's manifest records the run it was exported from, and the import refuses any other (the first pass's export
predates the field). Since f50cabcb a subagent run's card records review.base_run_checked; the four finished subagent
runs (starts-all-subagent, greedy-all-subagent and their *2 runs) predate it: the second-pass manifests carry base_run
and were checked, the first-pass ones do not, and that skipped check is recorded only in commit f50cabcb's message.
Its judge runs are tags starts-all-subagent2 and greedy-all-subagent2 (each reads the first subagent run, tag
*-subagent); merge starts-all2 and evaluate read them. Left as the rules have them: answers no pattern marks, as
"Psychoanalyst Sigmund Freud" (3 of the 2,000).

## State (2026-12-09)
Coded for the forced starts: greedy, answer (GPU), judge by rules and by Claude subagents in two passes, merge
(CPU), choose (GPU), evaluate (CPU, with the order-free selector). Done: the full greedy and answer runs (option-B
prompt); judge starts-all-subagent2 and greedy-all-subagent2 (two subagent passes); merge starts-all2; the full choose
run choose/2026-12-09_qwen3-32b_starts-all.shard1of20 .. shard20of20 (8 orders, 149,171 questions written of 149,171
expected; shards 1-19 at 0f06b66b, shard 20 at 094ad878, which differs from 0f06b66b only in evaluate and judge code,
so its choose rows come from the same code; evaluate accepts shards of different commits, since check_agree compares
settings only: right for this run only because of that diff, checked by code review on f26fe357). Not run: evaluate. Running: the sampling runs. gen_select's merge and
choose wait for the sampling runs.

## Open (the user's choice)
1. (closed 2026-12-09: Claude subagents, two passes, section "The subagent review".)
2. (closed 2026-12-09: the full choose run ran, State.)
3. gen_select: whether a free rule filters the sampled texts that give no answer; every distinct text or the top k,
   by count or by probability; one choice run per temperature or one over all (after the full sampling runs).
4. How many options the choice question may show for gen_select (the forced starts show all: user, 2026-12-09).
5. Whether later runs fix the capitalised relation names of the few-shot prompt (above).
6. Not this experiment's, for the user: whether starts_choice on authorship also switches to the unnumbered choice
   question (asked on 2026-12-09, not answered).
7. (closed 2026-12-14: the strict score was dropped, the user; one score, Mallen's rule, on which any judged answer
   of the direct reply counts; evaluate section.)

## Cost (estimates, not measured)
- greedy: 18,647 short answers, under an hour on one H200.
- answer: authorship took about 10-12 H200 hours for 9,108 papers x 32 candidates of up to 96 tokens; 18,647 texts x
  32 is about 2 times that, less if `max_new_tokens` is lower.
- sample: section "sample".
- judge: no money: rules, then Claude subagents in this session (the user, 2026-12-09); the first estimate, about 70 USD through OpenRouter, is in section "judge".
- choose: up to 8 short questions per text id (n_orders 8: 149,171 for the 18,647 texts, of which 2 have 6 options and 1 has 7).

## Changes
- 2026-12-14: merge takes `first_candidates` (all, or the first N); configs for the groups of the first 8 and 16
  starts (merge, choose, evaluate; the user).
- 2026-12-14: evaluate scores with Mallen et al.'s rule only (the user: score as the original authors do); the
  strict score and its columns removed (scoring.py, tables.py); Open 7 closed.
- 2026-12-09: written (popqa-port); revised three times the same day after three rounds of two independent reviews (one
  against the conversation, one against the code and data), and with the user's answers of that day (copy the code;
  data in git and on Hugging Face; 4 temperatures; the folder popqa/); a third round of reviews added the smoke run
  spread over every (source, relation) group, the judge's whole-word copy check and unjudged texts, the choice reply
  that names no option, the per-text choice token limit, the strict rule for gold strings of 3 characters or fewer,
  and the Open list. Coded the same day: the question reader, the open question, the copied model code and the steps
  greedy, answer, sample (not run).

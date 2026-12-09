# PopQA: facts about the data (read 2026-12-08)

Facts we may need when PopQA (and LongTailQA's parts, sections 10-11) become the second testbed beside paper authorship. Every number below was counted by
the popqa-port session from the files named in section 1 (a CPU scan, Python standard library), unless the line
names another source. Sections 1-9 were checked on 2026-12-08 by an independent agent that recounted every number with
its own code and re-read the quoted sources; its 12 corrections are in. Sections 10-12 were added on 2026-12-09 and checked the same day by another independent agent (its own code; 47
items confirmed; its corrections and added facts are in). "Prior work" lines quote the paper they cite. Nothing here is a decision; the port's
decisions go to README.md in this folder.

## 1. Files

| File | Source | Size | sha256 |
|---|---|---|---|
| test.tsv (PopQA) | https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv | 5,205,200 bytes | 9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b |
| DisambPopQA.csv (LongTailQA's PopQA part) | https://huggingface.co/datasets/willx7890/LongTailQA/resolve/main/DisambPopQA.csv | 514,713 bytes | 4ebbc53819310279f8bab48c00b0c1324f6defdd8f3d434e867e00069493ec03 |
| DisambEntityQA.csv (LongTailQA's EntityQuestions part; section 10) | https://huggingface.co/datasets/willx7890/LongTailQA/resolve/main/DisambEntityQA.csv | 344,817 bytes | f4f9aaa727e0f360c8e1c759c1ad186e2086ff46b3f869f1a7bfa22d6d977d3e |
| DisambWITQA.csv (LongTailQA's WITQA part; section 11) | https://huggingface.co/datasets/willx7890/LongTailQA/resolve/main/DisambWITQA.csv | 639,828 bytes | 9db2041b7dcf0cf8cbea2236f73c0b35ed721a704e7689919ad04e2779daf8ec |

- The first two downloaded 2026-12-08, the last two 2026-12-09, each with the user's yes; not in the repo yet (they go into the port folder's data/inputs/ with
  a manifest row once that folder is approved).
- PopQA's paper: Mallen et al. 2023, "When Not to Trust Language Models" (arXiv 2212.10511). Licence of the data:
  not stated on its Hugging Face card; the paper's code repository (github.com/AlexTMallen/adaptive-retrieval) is MIT.
- LongTailQA: Xiong et al., LREC 2026 (aclanthology.org/2026.lrec-1.405); its Hugging Face card says licence MIT.
- test.tsv is tab-separated with a header row. The list columns (`possible_answers`, `s_aliases`, `o_aliases`) are
  JSON arrays stored as strings (they must be parsed; all 14,267 parse). DisambPopQA.csv is comma-separated with the
  same 17 columns in another order (`question`, `possible_answers` first).

## 2. Columns (test.tsv)

| Column | Meaning | Note |
|---|---|---|
| id | row id | unique in all 14,267 rows |
| subj | subject name as shown in the question | empty in 3 rows (section 4) |
| prop | relation name (16 values) | |
| obj | one gold object (the row's own) | always inside `possible_answers` |
| subj_id, prop_id, obj_id | the release's integer ids | subj_id and s_uri map one to one |
| s_aliases, o_aliases | other names of the subject / of `obj` (JSON list) | |
| s_uri, o_uri | Wikidata entity URLs | |
| s_wiki_title, o_wiki_title | Wikipedia page titles | o_wiki_title empty in 17 rows |
| s_pop, o_pop | monthly Wikipedia page views of subject / object | o_pop is -2 in 18 rows |
| question | the question text (a template filled with `subj`) | |
| possible_answers | every accepted answer string (JSON list) | section 5 |

## 3. Questions and relations

Each relation has one template; `question` is it filled with `subj` in every row (checked: only the 3 rows with an
empty `subj` differ, section 4).

| prop | prop_id | Questions | Template |
|---|---|---|---|
| director | 526 | 1,999 | Who was the director of [subj]? |
| screenwriter | 533 | 1,999 | Who was the screenwriter for [subj]? |
| genre | 91 | 1,619 | What genre is [subj]? |
| producer | 164 | 1,520 | Who was the producer of [subj]? |
| author | 484 | 1,514 | Who is the author of [subj]? |
| composer | 639 | 978 | Who was the composer of [subj]? |
| country | 182 | 838 | In what country is [subj]? |
| capital | 422 | 645 | What is the capital of [subj]? |
| place of birth | 218 | 584 | In what city was [subj] born? |
| father | 257 | 570 | Who is the father of [subj]? |
| sport | 560 | 547 | What sport does [subj] play? |
| occupation | 22 | 532 | What is [subj]'s occupation? |
| capital of | 97 | 363 | What is [subj] the capital of? |
| religion | 106 | 338 | What is the religion of [subj]? |
| mother | 292 | 187 | Who is the mother of [subj]? |
| color | 472 | 34 | What color is [subj]? |
| total | | 14,267 | |

- Prior work (Mallen et al. 2023, Sec. 4.1): "We use a simple template "Q: <question> A:" to format all of our
  questions"; 15-shot for GPT-Neo and OPT, zero-shot for GPT-3.

## 4. Subjects, repeated questions, ambiguity

- Distinct subject entities (s_uri): 12,244. Distinct subject names (subj text): 10,415.
- Questions per subject entity: 1 for 10,752 entities, 2 for 1,111, 3 for 277, up to 9. 1,277 entities are asked
  under more than one relation.
- Same name, different entity, inside PopQA: 1,094 subject names belong to more than one entity, covering 3,846
  rows (e.g. "Paris" names 10 entities: the city and others).
- Repeated question texts: 881 texts are asked in more than one row (2,080 rows; at most 40 times: "Who was the
  screenwriter for Pilot?"). Two kinds:
  - Same entity and relation, one row per gold object: 354 (entity, relation) pairs cover 821 rows (group sizes 2 to
    9). In every such group each row's `possible_answers` is the same list (the answers of the whole group); the rows
    differ in the object columns (obj, obj_id, o_uri, o_wiki_title, o_pop, and o_aliases in 298 of the 354 groups). Example: "What genre is Nine Inch Nails?" appears twice, obj industrial metal and industrial
    rock. Unique (entity, relation) questions: 14,267 - 821 + 354 = 13,800.
  - Same text, different entities: 585 question texts are shared by different entities (1,385 rows), e.g. "What is
    Will Smith's occupation?" for two different people with different answer lists. The question alone cannot tell
    them apart.
  - The two kinds overlap: 126 rows belong to both (821 + 1,385 = 2,206 > 2,080); 296 of the 881 texts are of the
    first kind only.
- No (subject, relation, object) triple repeats by ids. By text one does: (Madrid, capital of, Spain), ids 2141672
  and 2141673, with different obj_id.
- Empty subject: 3 rows (ids 305622, 1703675, 1227912), questions "Who was the screenwriter for ?", "Who is the
  author of ?", "What is the capital of ?"; their s_wiki_title says what was meant ('71 (film), DC vs. Marvel,
  Noginsky District).
- Very short subject names (1-2 characters): 148 rows (e.g. "What is Ai's occupation?", "What genre is 22?").
- Hugging Face discussions on the dataset (read 2026-12-08): "type of possible_answers is string, not list" and
  "More than 1k questions are duplicated" (the repeated texts above).
- Prior work (LongTailQA, Sec. 3.2): in PopQA's long-tail subset (s_pop < 100), 463 of 1,399 questions (33.1%) have
  a subject whose name is shared by other Wikidata entities with the same relation; the highest shares are director
  49.5%, genre 47.6%, producer 40.5% (as the paper reports).

## 5. Answers (`possible_answers`)

- Strings per question: min 1, median 2, mean 3.82, max 190 ("In what country is Asian Highway Network?"); 1 string
  in 4,076 rows. 284 of the 288 rows with exactly 19 strings are United States of America (its alias list).
- `obj` and all of `o_aliases` are inside `possible_answers` in every row. 1,457 rows (10.2%) also hold strings of
  other gold objects (e.g. Poe's occupation: obj playwright; also journalist, poet). Most in screenwriter 455,
  producer 239, genre 159, capital of 155, occupation 113. 819 of the 1,457 are rows of the 354 repeated groups
  (section 4); the other 638 hold several gold objects in one row.
- 117 rows repeat a string inside their own list.
- Very short answer strings (count of rows having at least one):
  - 1 character: 54 rows (🏈 22, W 13, ⚾ 9, Q 7, 🛕 2, ॐ 2, 0 1);
  - 2 characters: 1,163 rows (US 286, SF 56, CA 46, ca 45, fr 43, FR 43, BB 40, ir 38, 🇮🇷 38, PL 33, IN 30; UK 18);
  - 3 characters: 1,520 rows (USA 289, U.S 286, pol 152, pop 72, Pop 71, doc 60, CAN 45, can 45, jas 44, jaz 44).
  So a plain case-insensitive substring match accepts any reply containing the letter "w" on the 13 rows whose
  answers include "W" (place of birth 6, color 5, capital 2), and "in" where the answers include "IN" (India).
- Replies that give no answer can score correct under that match: "I don't know." on 27 rows (through W, NO, ON),
  "I'm not sure, I cannot answer that question." on 129 rows (through CA, CAN, ES, W), "The answer is unknown." on
  46 rows.
- Answer strings found inside the question text itself: as whole words in 334 rows (307 distinct questions; rows
  per relation: capital 119, country 57, capital of 52, father 37, sport 33, ...), e.g. "In what city was Valdemar
  III of Denmark born?" with answer string Denmark; as plain case-insensitive substrings in 437 rows (404 distinct
  questions; includes short strings such as "pol" in "de la Pole"). A model that repeats the question can be scored correct on these rows.
- Objects with a comma: 54 (e.g. "Washington, D.C."); with " and ": 35. Non-ASCII characters (emoji and flags included) in obj:
  74 rows; in some answer string: 1,139 rows (letters only: 73 and 725). Words per obj: median 2, max 8; one word in 3,085 rows.
- Answer concentration per relation (distinct obj; share of the most common obj):

| prop | distinct obj | most common obj | share |
|---|---|---|---|
| color | 5 | red | 25 / 34 = 73.5% |
| sport | 49 | association football | 327 / 547 = 59.8% |
| religion | 70 | Catholic Church | 135 / 338 = 39.9% |
| country | 107 | United States of America | 277 / 838 = 33.1% |
| occupation | 84 | politician | 139 / 532 = 26.1% |
| genre | 283 | rock music | 68 / 1,619 = 4.2% |
| place of birth | 434 | Paris | 13 / 584 = 2.2% |
| composer | 624 | Richard Rodgers (tied with Ilaiyaraaja) | 17 / 978 = 1.7% |
| author | 1,158 | Isaac Asimov | 22 / 1,514 = 1.5% |
| capital | 584 | London | 7 / 645 = 1.1% |
| father | 524 | Zeus | 6 / 570 = 1.1% |
| mother | 173 | Themis (tied with Rebecca, Mary of Teck) | 2 / 187 = 1.1% |
| producer | 1,133 | Andy Warhol | 13 / 1,520 = 0.9% |
| screenwriter | 1,468 | Charlie Chaplin | 16 / 1,999 = 0.8% |
| capital of | 356 | Kingdom of England (tied with United States of America) | 3 / 363 = 0.8% |
| director | 1,521 | Kim Manners | 8 / 1,999 = 0.4% |

## 6. Popularity (`s_pop`)

- min 2, 10th percentile 100, 25th 235, median 975, 75th 5,785, 90th 32,052, max 15,101,521.

| s_pop | Questions |
|---|---|
| 0-9 | 18 |
| 10-99 | 1,381 |
| 100-999 | 5,791 |
| 1,000-9,999 | 4,259 |
| 10,000-99,999 | 2,235 |
| 100,000 and more | 583 |

- s_pop < 100: 1,399 questions (the long-tail subset of Self-RAG and later papers); s_pop < 30: 92.
- Per relation (median; questions < 100; < 1,000): occupation 285, 121, 371; place of birth 175, 173, 498; genre
  866, 113, 859; father 1,507.5, 27, 242; country 199, 274, 646; producer 2,388, 37, 516; director 996, 95, 1,004;
  capital of 15,648, 5, 61; screenwriter 1,777, 42, 782; composer 1,533, 48, 384; color 31,457, 0, 1; religion
  1,971, 40, 147; sport 150, 196, 435; author 385.5, 198, 1,068; mother 7,812, 1, 37; capital 25,227, 29, 139.
- The long-tail 1,399 by relation: country 274, author 198, sport 196, place of birth 173, occupation 121, genre
  113, director 95, composer 48, screenwriter 42, religion 40, producer 37, capital 29, father 27, capital of 5,
  mother 1, color 0. Country and sport, the guessable relations of section 5, make a third of it.
- Prior work: s_pop is "Wikipedia monthly page views" (Mallen et al. 2023, Sec. 3.2); the period is not stated.
  LongTailQA (Sec. 3.1.2) found that PopQA's < 100 threshold corresponds to < 30 views in 2023.

## 7. DisambPopQA (LongTailQA's PopQA part)

- 1,399 rows; their ids are exactly PopQA's ids with s_pop < 100; 15 relations (no color).
- Only `question` differs from PopQA: 460 questions rewritten, every other column identical (the paper counts 463
  ambiguous questions; 460 rewritten in the released file).
- Rewritten per relation: country 90, author 90, genre 74, director 60, place of birth 36, occupation 21,
  screenwriter 21, composer 21, sport 20, producer 19, father 5, religion 1, mother 1, capital 1.
- Examples: "What is John Finlay's occupation?" -> "What is the occupation of John Finlay, the Canadian public
  figure?" (answer politician); "What is Jim Brown's occupation?" -> "What is Jim Brown's occupation as a
  Canadian?".
- 20 rewritten questions are wrapped in literal double quotes; some change the template ("Where is Breitenfelde
  located?").
- 13 rewritten questions contain an answer string (7 of them only because of the rewrite; 5 as whole words), e.g. "What was the occupation of John Barnes, the English
  Benedictine monk from the 17th century?" (answer monk); some only through short strings ("in", "ca").

## 8. How prior work scores PopQA (read 2026-12-08)

| Paper | Rule | Questions |
|---|---|---|
| Mallen et al. 2023, Sec. 3.1 | "correct if any substring of the prediction is an exact match of any of the gold answers" | all |
| Self-RAG (Asai et al. 2023), Sec. 4.1 | "whether gold answers are included in the model generations instead of strictly requiring exact matching" | 1,399 (s_pop < 100) |
| CRAG (Yan et al. 2024), App. B.1 | "Accuracy", following Self-RAG | 1,399 |
| LongTailQA (2026), Sec. 4.1 | "case-insensitive substring matching against the ground-truth answer list(s)" | 1,399 + other sets |
| Search-R1 (Jin et al. 2025), Sec. 4.3 | Exact Match | not stated |
| FlashRAG (2024), Table 3 | F1 (table header) | 14,267 in its Table 2; how many it evaluated is not stated |
| Fan et al. 2026 (arXiv 2605.29648), App. D.4 | substring both ways after normalisation (answer contains a reference or is contained in one); one-way rescoring changed macro accuracy over TriviaQA, NQ-Open and PopQA together by 0.31 to 1.48 points (Llama-3.2-3B) | all |

## 9. The neighbouring student group (deck ~/Downloads/deliverable5.pdf, read-only)

- Slide 11: "PopQA: 11 relations and 10,231 questions"; the slides do not say which 11.
- Slide 6: correct = some normalised answer string is a substring of the normalised generation.
- Slide 7: a probe split of all 14,267 rows (train 9,987, validation 2,140, test 2,140) with a "Groups" column
  (7,272 + 1,600 + 1,543 = 10,415 = the number of distinct subject names, so grouped by name: an inference); correct
  rate 27.8%, 27.9%, 24.9%; the model of that table is not stated on the slide.
- Slide 16: their 4-option question = the correct answer and three answers of the same relation.

## 10. DisambEntityQA (LongTailQA's EntityQuestions part; counted 2026-12-09)

- Source dataset: EntityQuestions (Sciavolino et al. 2021; 22,075 template questions, 24 relations, LongTailQA Sec.
  3.1.2). LongTailQA kept subjects under 30 average monthly page views in 2023 (it computed the views itself; the file
  has no popularity column) and rewrote ambiguous questions; only the rewritten (disambiguated) text is in the file.
- 2,882 rows, comma-separated, header row, UTF-8 without BOM, no empty cell, no cell with outer spaces. 7 columns:
  `question`, `answer`, `subject`, `wikidata_id`, `wikipedia_title`, `relation` (P id), `relation_name`. No id column:
  a row is known only by its place in the file.
- `answer` is ONE string per row (no alias list; none starts with "[" or holds "|" or ";"): 3 to 49 characters,
  median 10; 8 hold a comma ("Royal College, Colombo"). So a reply that writes the object another way ("USA" for
  "United States of America") does not match it.
- 23 relations: Location 462, Country 413, Place of birth 270, Place of death 224, Educated at 211, Occupation 207,
  Position played on team / speciality 177, Performer 122, Capital 91, Language of work or name 83, Owned by 81,
  Record label 79, Country of origin 74, Location of formation 73, Headquarters location 72, Author 69, Genre 62,
  Manufacturer 44, Creator 22, Child 20, Founded by 13, Spouse 11, Notable work 2.
- Guessable relations (share of the most common answer): Position played on team midfielder 144 / 177 = 81.4%;
  Country of origin United States of America 45 / 74 = 60.8%; Occupation politician 102 / 207 = 49.3%; Language of
  work French 14 / 83 = 16.9%; Country Iran 68 / 413 = 16.5%; Genre jazz 10 / 62 = 16.1%.
- 2,881 distinct question texts; the one text twice, "Where is the painting Danaë by Titian housed?", has different
  gold answers (Museo del Prado; Hermitage Museum, whose row's subject is another painting). 2,870 distinct
  wikidata_id, 2,869 distinct subjects; no two rows identical. `subject` is inside the question in 2,872 rows; some of
  the 10 others cannot be answered ("Who is the author of the book titled?"). In 2 rows the answer equals the subject.
- Questions holding a double quote: 25; not ending in "?": 5.
- The answer is inside the question (case-insensitive) in 172 rows, e.g. "Where is the headquarter of Unaizah
  Municipality?" with answer Unaizah.
- Questions with a non-ASCII character: 367; wrapped in double quotes: 5; all NFC.

## 11. DisambWITQA (LongTailQA's WITQA part; counted 2026-12-09)

- Source dataset: WITQA (Maekawa et al. 2024): questions written by GPT-3.5 from Wikidata triples and Wikipedia
  passages, 32 relations; LongTailQA took the subset of subjects under 100 monthly page views that WITQA's authors
  provided (Sec. 3.1.3; LongTailQA did not filter it itself) and rewrote ambiguous questions. The file
  has no popularity column.
- 2,256 rows, comma-separated, header row, UTF-8 without BOM, no empty cell, no cell with outer spaces. 11 columns:
  `question`, `possible_answers` (a JSON list stored as a string; all 2,256 parse to lists of strings), `subject`,
  `predicate`, `object` (Wikidata ids), `object_surfaceform`, `triple`, `sub_pred`, `subject_label`,
  `predicate_label`, `object_label`. No id column: a row is known by its place in the file, or by `triple` (2,256
  distinct) or `sub_pred` (2,256 distinct).
- `possible_answers`: 1 to 257 strings, median 4, mean 5.67; `object_label` and `object_surfaceform` are inside it in
  every row; 197 rows hold a string with a comma, 1 a string with ";".
- **26 rows hold an EMPTY string in `possible_answers`** (capital of 15, cuisine 5, published in 2, language used,
  occupation, characters, father 1 each), e.g. "What language is widely used in Cabatuan, a municipality in the
  Philippines?" with ["", "tgl", "Kinaray-A", ...]. A substring match that keeps the empty string accepts ANY reply
  on these 26 rows.
- Strings of 1-2 characters: 992 (🇮🇷 50, ir 50, fr 32, FR 27, US 21, 🏈 21, ES 14, DE 13, de 13); with the 26 empty
  strings, 1,018 of 0-2 characters. One-character strings: 35 (🏈 21, W 3, ⚾ 3, ॐ 2, 🛕 2, G 2, Y 1, 🤡 1): a
  case-insensitive substring match accepts any reply holding the letter w, g or y on those rows. "I don't know." is
  accepted on 13 rows by such a match without the empty strings, on 39 with them.
- 233 rows hold strings that differ only in case (fr / FR). 564 cells write characters as \u escapes, so the cell
  must be parsed (json.loads) before matching. Invisible characters: 16 zero-width or direction marks (U+200F 14,
  U+200D, U+200E) inside answer strings, 3 no-break spaces in `subject_label`; one answer string holds a double space
  ("Richard  Babington").
- 32 relations: country 257, sport 242, capital 134, country of citizenship 130, religion 124, educated at 123, place
  of birth 112, occupation 111, architectural style 110, author 64, father 63, publisher 62, director 60, relative 57,
  composer 51, cuisine 50, capital of 50, genre 49, color 47, doctoral advisor 43, mother 41, industry 38, medical
  condition 32, broadcast by 31, producer 29, language used 27, location of first performance 25, screenwriter 25,
  characters 23, published in 22, executive producer 13, director of photography 11.
- Guessable relations (share of the most common `object_label`): color black and white 36 / 47 = 76.6%; religion
  Catholic Church 65 / 124 = 52.4%; sport association football 81 / 242 = 33.5%; architectural style Greek Revival
  architecture 28 / 110 = 25.5%; medical condition tuberculosis 7 / 32 = 21.9%; country Iran 50 / 257 = 19.5%;
  language used French 5 / 27 = 18.5%.
- 2,255 distinct question texts; the one text twice, "What sport does the forward position participate in?", has
  different gold answers in its two rows (association football; ice hockey). 2,241 distinct subjects;
  `subject_label` is inside the question in 2,183 rows (as written). Some non-empty answer string is inside the
  question in 294 rows by case-insensitive substring ("ng" inside "language" counts), 249 as written, 237 as whole
  words.
- Questions holding a double quote: 122; not ending in "?": 4.
- Questions with a non-ASCII character: 286; wrapped in double quotes: 1; all NFC.

## 12. Prior work's scoring code (read 2026-12-09 from the public repositories)

- Mallen et al. (github.com/AlexTMallen/adaptive-retrieval, run_model.py): the prediction is the reply's first line
  after a leading "\n\n" is dropped (lines 81-83 and 93-95); a row is correct when some string of `possible_answers` is in it as
  written, in lower case, or capitalised (`pa in pred or pa.lower() in pred or pa.capitalize() in pred`, line 275). So
  it is not fully case-insensitive: "PARIS" in a reply does not match "Paris".
- Self-RAG (github.com/AkariAsai/self-rag, retrieval_lm/metrics.py lines 83-87, `match`): some gold string is in the
  whole reply, case-sensitive (`gt in prediction`). Control tokens and line breaks are removed first only when the
  model was asked once (run_short_form.py line 179) or on closed tasks (line 187); on an open task with retrieval the
  best path's text is scored as written (lines 192-197).
- LongTailQA: the paper says case-insensitive substring matching (Sec. 4.1); its code was not read.

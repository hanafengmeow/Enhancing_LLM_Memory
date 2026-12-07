# popqa-port: standing instructions

- 2026-12-07 (user, via session local_c7474e71): every experiment of the project (CAA in src/elm, core/, caa2/, bipo/, gen_select/, starts_choice/, analysis/, experimental/) should be able to run on PopQA (Mallen et al. 2023, Hugging Face akariasai/PopQA) as a second testbed beside paper authorship; the method is meant for any (subject, relation, answer) fact.
- 2026-12-07: phase 1 is read-only: each experiment's data assumptions, PopQA's structure, the mapping per experiment, the port order and the cost of each (GPU runs, paid API calls). No folder, file or code beyond SESSIONS.md and this folder before the user's yes on the plan; where the port lives is her call.
- 2026-12-07: no download of PopQA or any file before the user's yes in this window (name the file, its source and its size first); no GPU run or paid API call without her yes; never write under ../dataset/, data/external/, a finished run or a used split; never read .env.
- 2026-12-07: replies in Chinese, conclusion first, every term explained with an example; code goes to code-review through the coordinator before it is called done.

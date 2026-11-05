# analysis: what each analysis asks, and the change log

analysis/ holds no method and no research design of its own: each analysis answers one question about finished runs of
the methods, and the question, the decision it serves and the reading rule are written here when the analysis is added.

## first_name (2026-11-04, user)

Question: how far is the true first author from the first name the model writes? Decision it serves: whether to build
a steering vector from "the true list against the model's own greedy answer" (caa-next). Such a vector is one direction
shared by every paper, so it can only flip first names whose true alternative is already close in probability: if, among
the known papers whose greedy first name is wrong, many have the true first author within a factor of 2-10 of the greedy
first name, the vector has something to flip and is built with a dose-matched scan; if almost none do, no shared push
can reach them and the GPU time goes to the new methods instead.

Data: gen-select's Step 1 sample run (30 answers per paper at temperature 0.7, with each token's log p under the model's
own distribution, the same prompt as CAA's Step 1) and CAA's Step 1 greedy answers with the groups of split v3's label
run (copies in data/inputs/). Reading rule: src/analysis/first_name/README.md. Side question answered from the same
inputs: when the greedy first name is true, are the later names true more often (the chain question)?

## Changes
- 2026-11-04: analysis/ created with first_name (user: "在最外面写个 analysis 的文件夹 说明这个是 crossing 方法进行数据分析的").

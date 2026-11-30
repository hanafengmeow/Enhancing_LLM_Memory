"""The answer step (GPU): per paper one pool of candidate answers (forced answer starts, or the stored ordinary
samples) with their forward scores, the distinct author lists of each menu, and per menu a numbered question asked in
several orders: the answer as written and its raw read-out. The pool sees a paper without its true authors; nothing is
parsed, picked or scored here."""

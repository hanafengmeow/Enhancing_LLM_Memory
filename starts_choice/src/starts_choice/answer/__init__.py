"""The answer step (GPU): per paper one pool of candidate answers (forced answer starts, or the stored ordinary
samples) with their forward scores. The pool sees a paper without its true authors; the model only generates here:
nothing is grouped, picked or scored."""

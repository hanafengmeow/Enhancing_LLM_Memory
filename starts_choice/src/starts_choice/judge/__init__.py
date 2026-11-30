"""The judge step (an outside model through OpenRouter; no GPU): every candidate of the answer runs is read and labelled
as a list of author names, names with other words, no names, or broken. The true authors are never sent; nothing is
scored here."""

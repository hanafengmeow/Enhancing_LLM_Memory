"""The answer step (GPU): per distinct question text, the 32 most likely distinct first answer tokens, each forced
and continued greedily, with every candidate's forward score: starts_choice's forced starts on popqa's open question
(docs/designdoc.md)."""

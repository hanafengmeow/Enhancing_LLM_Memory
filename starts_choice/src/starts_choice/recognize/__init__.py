"""The recognize step (GPU): the model recognises its own candidate names, one score per spelling of a bound people
pool, by scheme A (each candidate alone, Yes or No) or scheme B (balanced windows of up to 8, the model copies the
names it picks); every raw measurement is stored, nothing is selected here."""

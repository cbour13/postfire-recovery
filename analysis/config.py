"""Registered inference settings shared by the analysis scripts, gathered in
one place after an audit of the code: the seed, draw counts, confidence level,
test size and the 15-year horizon. Each script keeps its own module-level names
and sets them from here, so a change shows up in one place. tests/test_config.py pins the
registered values.

The build's own settings (the threshold bootstrap's 1,000 draws and seed 42,
the 10th percentile, the correlogram bins) stay in sql/intermediate_models.py,
which the build runs as its own script.
"""
SEED = 42
LEVEL = 0.95               # confidence intervals
ALPHA = 0.05               # the family-wise test size after Holm
HORIZON = 15               # "recovered by year 15"
N_DRAWS_WILD = 9999        # wild cluster bootstrap: H1, H2, H4 and the tipping point
N_DRAWS_WILD_OTHER = 999   # wild cluster bootstrap: exploratory terms
N_DRAWS_CLUSTER = 999      # cluster (fire) bootstrap, plain and re-pooling
N_DRAWS_PIPELINE = 999     # H4's whole-pipeline bootstrap
N_DRAWS_BLOCK = 199        # stage 1's within-fire block bootstrap of the fire effects

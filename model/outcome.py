"""The outcome score's sample (docs/model_spec.md, section 6; section 5.6,
item 1, of my written plan for the second round of analysis, kept outside the
repository; decision D14, docs/deviations.md; added after the first results
were seen).

For a fold's held-out older fires: the labeled points with a settled year-15
status. Positive = not recovered by year 15 under H4's definition (a
recovery interval that spans year 15 counts as not recovered; a point
censored before year 15 is left out and represented through the weights).
Weight = area x the censoring weight at the summer that settled the status,
as H4 weights (model/labels.tuning_weights, checked against h4.py), with the
censoring weights of the fold's held-out fires, which come from the training
fires' models.
"""
import numpy as np

import labels as lb


def outcome_sample(status, recovery_upper, ri15, tau15, obs_code, obs_year, area, C, older, test, labeled):
    """keep, positive, weight for every point; keep is False off the fold's
    held-out older labeled points and where the status is not settled."""
    status = np.asarray(status, dtype=object)
    scope = np.asarray(older, dtype=bool) & np.asarray(test, dtype=bool) & np.asarray(labeled, dtype=bool)
    # Points out of scope must not stop the weight step: give them a status it leaves out.
    scoped = np.where(scope, status, "censored_before_15")
    keep, positive, weight, _ = lb.tuning_weights(scoped, recovery_upper, ri15, tau15, obs_code, obs_year, area, C)
    return keep & scope, positive, weight

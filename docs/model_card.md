# Model card: risk of slow vegetation recovery after a California wildfire

**Status.** Final version. Later changes are listed in docs/deviations.md. It replaces the earlier card for the archived run, kept as `docs/archive/model_card_v1.md`.

- Every performance number on this card comes from fires that were held out of fitting, tuning and the setting of the label cutoffs, with one exception: the stable-points row (sections 4 and 8.2) is not strictly held out, because a label's stability is defined against the full-data label. The saved final fit is fitted on all 36 fires and is not scored on them.
- Every number here is read from a result file of this project, named under each table. No number is taken from outside the project.
- Everything the model validation adds to the registered model is labelled "added after the first results were seen". The first results are the first model run, on the archived data (`docs/model_spec.md`).
- Citations follow the checked reference list, `docs/references_checked.md`, and are collected in section 15.

## 1. What the model does

It ranks the points of one burned area by their risk of slow recovery, from values known within about a year of the fire (`docs/model_spec.md`, section 3). The model is a logistic regression on ten columns, feature set A. The registered one-standard-error rule picks it, and I confirmed the choice (`docs/deviations.md`).

**Scope.**
- *Validation.* The model's gain over severity is in shrubland fires, mostly recent ones.
- *The external test* (section 7.1). The pre-set reading is met: +0.0644 over all test fires. But the lead leans on a few fires with few slow points, and the median per-fire lead is +0.020 (derived). No test by vegetation group was set in advance. The shrubland test fires give +0.0988, +0.0559 without SESNON (derived), and the gain's location in recent shrubland is not reproduced.
- *Where the training shrubland lies.* The shrubland fires the model was trained on lie in three EPA Level III ecoregions: 6, Central California Foothills and Coastal Mountains; 8, Southern California Mountains; and 85, Southern California/Northern Baja Coast. Each fire is placed by a point inside its perimeter, as I decided before the external test was run; by its centroid, RANCH falls in ecoregion 78. Shrubland elsewhere, such as the Sierra Nevada, may recover less, and the test held only four shrubland fires outside the three, three of them in the Sierra Nevada.
- *Forest and the year-15 outcome.* In forest fires the model adds little to severity. On the year-15 outcome its lead over the 10 older test fires is +0.0019, a point estimate with no interval; constrained boosting's is +0.0658.

"Slow" is defined in section 4. The score that every comparison uses is defined in section 7.

## 2. Read this first

1. **The pick is a close call.** The rule takes the simplest model whose mean score is at or above a bar: the best model's mean, 0.3995 (constrained boosting), minus one standard error, 0.0384, which is 0.3610. The logistic scores 0.3624 and clears the bar by 0.0014. The paired form of the rule, reported beside the registered form, picks the interaction logistic instead. Source: `choice.csv`, `report.txt`.
2. **On feature set B or C the same step would land on the interaction logistic.** With every model on set B the bar is 0.3723; the logistic (0.3613) is below it and the interaction logistic (0.3808) above. On set C the bar is 0.3723; the logistic scores 0.3659 and the interaction logistic 0.3925. This is a side table, not the rule: the rule first chooses a feature set per model, and chooses A for all five. Source: `step_two_by_set.csv`.
3. **No model beats severity on the year-15 outcome after Holm's adjustment.** Scored against actual non-recovery by year 15 in the older fires, the chosen model is +0.0354 above severity (95% interval -0.0088 to +0.0797, p 0.112). The largest gain of the 15 comparisons is +0.0650 (constrained boosting on set B), and its adjusted p is 0.322. Source: `outcome.csv`.
4. **In validation the gain is in recent shrubland; the external test did not reproduce that location, and the overall figure depends on the sample's mix of fires.**
   - Over shrubland fires the chosen model scores 0.3562, against 0.2288 for severity.
   - Over recent fires its lead is +0.1042 (p 0.002); over older fires it is +0.0183 (p 0.292).
   - Over the 8 recent shrubland fires its mean lead is +0.2096, and it is ahead in all 8.
   - Without the seven recent fires that fail the older fires' written screens (ALAMO, THOMAS, APPLE, RANCH, LAKE, CARR, COUNTY), six of them recent shrubland, the overall lead is +0.0342 (-0.0091 to +0.0774, p 0.117) instead of +0.0610 (section 8.1).
   - On the external test the lead is +0.0750 over the 4 recent shrubland fires with a score, and +0.1179 over the 5 older shrubland fires, +0.0367 without SESNON (derived from `j_by_fire.csv`; section 7.1). So the test does not reproduce the gain's location in recent shrubland.

   Source: `primary.csv`, `older_recent.csv`, `lead_by_group.csv`, `without_seven/model.csv`.
5. **Little gain in forest.** Over forest fires the chosen model scores 0.3648 against 0.3620 for severity, and the comparison models score 0.3678 and 0.3691. No test was made by vegetation group in this run. Fitted on the older fires and scored on the recent ones, its lead over the 10 recent forest fires is +0.0415 (section 8.3). At the external test's forest fires it is +0.0334, and +0.0111 without ISLAND (section 7.1). Source: `primary.csv`.
6. **No gain under the NDVI label or the own-threshold label.** With "slow" defined on NDVI, the chosen model is -0.0105 from severity (95% interval -0.0228 to +0.0017, p 0.089). With "slow" defined as below the fire's own threshold, it is -0.0016 (-0.0092 to +0.0060, p 0.662). Source: `label_checks.csv`.
7. **The predictions rank points within a fire. They are not probabilities for a single fire.** Pooled over all held-out fires the predictions are close to calibrated (intercept +0.0282, slope 0.964). Fire by fire they are not: the slope runs from 0.04 to 2.21 and the intercept from -2.61 to +1.60. Source: `calibration.csv`.

## 3. Data

- **Fires.** 36 California fires mapped by MTBS (Eidenshink et al., 2007): 18 older fires, ignited from September 2002 to July 2010, and 18 recent fires, ignited from July 2017 to September 2020. 19 are forest fires and 17 shrubland fires: 9 and 9 among the older fires, 10 and 8 among the recent ones. Source: the warehouse table `mart_fire_summary`.
- **Clusters.** The fires form 33 clusters. CARR, HIRZ and DELTA are one cluster, APPLE and EL DORADO another, and every other fire is its own. Every split keeps a cluster whole. Source: `mart_fire_summary`, `model/registered_folds.csv`.
- **Points.** The kept sample is 54,087 points, 29,648 of them burned (`docs/model_spec.md`, section 1). 27,929 burned points carry a label: 16,856 in forest fires and 11,073 in shrubland fires; 13,476 in older fires and 14,453 in recent fires. Source: `model_labels.csv`.
- **Weights.** Each labeled point is weighted by the burned area it stands for times its inverse probability of censoring weight at year 3 (Robins & Finkelstein, 2000).
- **Data products.** MTBS, Landsat, SRTM, NLCD, gridMET, PRISM and the soil layer were read through Google Earth Engine (Gorelick et al., 2017); the versions and dates read are in section 15. Source: `docs/model_spec.md`, section 4.

## 4. The label

A point is **slow** when its recovery index at year 3 (on NBR, the normalized burn ratio; Key & Benson, 2006) is below a cutoff, one cutoff for forest fires and one for shrubland fires.

The cutoff is found among older-fire points with a settled status at year 15. First the cutoff that best separates "not recovered by year 15" from "recovered" (sensitivity plus specificity minus 1), searched from -1.00 to 1.20 in steps of 0.01. Then the lowest cutoff whose value is within one standard error of the best (the one-standard-error rule; Breiman et al., 1984; Hastie et al., 2009), the standard error from 199 cluster-bootstrap draws with seed 42. Source: `docs/model_spec.md`, section 2.

| Vegetation group | Best cutoff | Chosen cutoff | Share of labeled burned area that is slow |
|---|---|---|---|
| Forest | 0.80 | 0.61 | 0.6222 |
| Shrubland | 0.44 | 0.15 | 0.1203 |

Source: `model_cutoffs_full.csv`, `label_shares.csv`. The shares use the weights of section 3.

- In every held-out test the cutoffs are tuned again on the training fires only, and the held-out fires are labeled with them.
- The recent fires have not reached year 15. They are labeled with cutoffs learned on the older fires.
- **Unstable labels.** A label is unstable when it differs from the main label in more than 10% of 199 bootstrap draws that redo the cutoffs. That is 6,266 of the 27,929 labeled points, 0.2226 of the labeled burned area (0.1988 in forest, 0.2528 in shrubland). Source: `label_shares.csv`. Scored on stable points only, the chosen model's lead over severity is +0.0666 (section 8.2). That row is not strictly held out: stability is defined against the full-data label, and keeping only stable points also keeps points far from the cutoff.
- **The label uses the recovery analysis's own rule, so that analysis's caveats apply to it** (added in a later revision). The cutoff is tuned against "not recovered by year 15" as `docs/findings.md` defines it: a point recovers the first time its NBR recovery index reaches its fire's bar, set from the fire's unburned controls, two observed summers in a row (an empirical threshold and a persistence requirement, the approach of Martín-Ortiz et al., 2026).
  - The bar is lower in shrubland, mainly because the index divides by shrubland's low baseline NBR, which turns the same variation in NBR into a larger spread of the index (exploratory, added after the results were seen; `docs/findings.md`, finding 2). So "not recovered" is rarer in shrubland partly for that reason.
  - The label inherits the registered bar, so "slow" means slow relative to a fire's own unburned variability, not slow against one standard shared by every fire (added in a later revision; how the bar shapes the forest and shrubland comparison: `docs/findings.md`, finding 2).
  - A recovery stands once confirmed, though some points fall below the bar again. Counted per later observed summer after a recovery is confirmed, 15.7% (12.7% to 19.0%) of recovered burned points' later summers are below their bar, against 9.3% (8.7% to 9.9%) for unburned controls under the same rule (exploratory, added after the results were seen; `docs/findings.md`, finding 3; `data/results_v2/followup2/b_rates_per_later_summer.csv`).
  - The pre-fire decline of burned points relative to their controls, and the drop in older shrubland's index at the 2012 to 2013 sensor switch, which the control adjustment does not cancel, are in the label as they are in the recovery analysis.
- **Severity's strength as a predictor is partly built in** (added in a later revision). MTBS severity classes are drawn from the drop in NBR across the fire (Eidenshink et al., 2007), and the label is the NBR recovery index three years later. A point with a deep drop therefore tends to be both class 4 and slow, so part of the link between severity and the label, and between any model using severity and the label, is mechanical (`docs/findings.md`, finding 1).
- **Baseline NDVI's link to the label may also be partly built in** (added after an independent review).
  - *Why.* Points with a low baseline have unstable ratio indexes and fall below a fixed cutoff more easily. The model's shrubland gain comes mainly through baseline NDVI (section 10), so part of it may be the model learning where the NBR-ratio label is unstable, not where recovery is slow.
  - *The other labels.* The gain vanishes under the own-threshold label (-0.0016) and the NDVI label (-0.0105) (section 8.2).
  - *The shrubland cutoff is unstable.* Holding out the Sierra Nevada region moves the chosen cutoff from 0.15 to 0.05, and the best cutoff from 0.44 to 0.22. The five random folds give chosen cutoffs of 0.06 to 0.16 (`checks/split_cutoffs.csv`).

## 5. Features

Feature set A, the registered set, used by the chosen model. How each column is made from a point's raw values is saved with the final fit (`final_fit/final_fit_recipe.json`).

| Column | How it is made |
|---|---|
| sev2, sev3, sev4 | 1 if the MTBS severity class is 2, 3 or 4; class 1, "Unburned to Low" in the mosaics' metadata, is the reference (Eidenshink et al., 2007) |
| elevation_m | elevation in metres (SRTM; Farr et al., 2007) |
| slope_deg | slope in degrees (SRTM; Farr et al., 2007) |
| northness | cos(aspect) x sin(slope) |
| dist_to_edge_m | distance to the fire's edge in metres |
| baseline_ndvi | baseline NDVI (normalized difference vegetation index; Rouse et al., 1974), from Landsat Collection 2 (U.S. Geological Survey; section 15) |
| log_acres | natural log of the fire's acres, the same for every point in a fire |
| forest | 1 for a forest fire, 0 for a shrubland fire |

Two larger sets were compared and are not used by the chosen model (`docs/model_spec.md`, section 3; sources and versions in `predictor_sources.csv`):

- **B** adds land-cover class (NLCD 2019 release), baseline NBR, the slope of NBR over the six summers before the fire, eastness, distance to the nearest unburned or low-severity pixel and the area of the point's high-severity patch (both from the MTBS severity mosaics; Eidenshink et al., 2007), and fire-level climate before the fire (gridMET; Abatzoglou, 2013).
- **C** adds long-run climate at the point (PRISM 1991 to 2020 normals, PRISM Climate Group) and soil water storage (Walkinshaw et al., 2020). C without soil is kept as a secondary row. Versions and dates read are in section 15.

## 6. The models compared and how the choice was made

Six models, simplest first, the order the rule uses (`docs/model_spec.md`, section 4), all fitted with scikit-learn (Pedregosa et al., 2011):

1. **Severity only.** Logistic regression on the severity indicators.
2. **Logistic.** Logistic regression on the feature set, unpenalized, standardized.
3. **L2 logistic.** The same with a tuned penalty.
4. **Interaction logistic.** Every point-level feature also multiplied by the forest indicator, with a tuned penalty.
5. **Constrained boosting.** Gradient boosting with predicted risk constrained not to fall as severity rises.
6. **Boosting.** Gradient boosting without the constraint.

Tuning happens inside each fold's training fires only.

Mean primary score over the 30 folds, by model and feature set:

| Model | Set A | Set B | Set C (with soil) | C without soil |
|---|---|---|---|---|
| Severity only | 0.3014 |  |  |  |
| Logistic (chosen) | 0.3624 | 0.3613 | 0.3659 | 0.3666 |
| L2 logistic | 0.3630 | 0.3593 | 0.3657 | 0.3637 |
| Interaction logistic | 0.3796 | 0.3808 | 0.3925 | 0.3867 |
| Constrained boosting | 0.3995 | 0.4096 | 0.4068 | 0.4105 |
| Boosting | 0.3969 | 0.4035 | 0.4095 | 0.4070 |

Source: `primary.csv`.

**The rule** (`docs/model_spec.md`, section 7), the one-standard-error rule (Breiman et al., 1984; Hastie et al., 2009), on the primary score:

1. Within each model, the smallest feature set whose mean is within one standard error of that model's best set. This chooses set A for all five models.
2. Across models, each on its chosen set, the simplest model within one standard error of the best. The best is constrained boosting on set A, 0.3995; its standard error is 0.0384; the bar is 0.3610. Severity only (0.3014) is below the bar. The logistic (0.3624) is the first model at or above it.

The standard error is the registered one: the square root of (1/30 plus 0.2) times the standard deviation of the best model's own 30 fold scores. Source: `choice.csv`.

**A reported check, not part of the rule.** The difference in mean score between the chosen model and each comparison model is smaller than the fold-to-fold standard deviation of either: the interaction logistic is 0.0171 above the logistic and constrained boosting 0.0370 above it, against standard deviations of 0.0603 (logistic), 0.0652 (interaction logistic) and 0.0796 (constrained boosting). Source: `fold_sd.csv`, `fold_sd_pairs.csv`.

## 7. Held-out performance

**Folds.** Cross-validation (Hastie et al., 2009) with the 33 clusters in 6 folds, repeated 5 times with seeds 42 to 46: 30 folds. Each fold's held-out fires take no part in fitting, tuning, standardization or the label cutoffs, and their censoring weights come from models fitted on the training fires. Source: `docs/model_spec.md`, sections 5 and 6.

**Primary score.** In each held-out fire, rank the labeled points by predicted risk, take the top 20% of the fire's weight, and record the share of the fire's slow weight that this catches. A fold's score is the mean over its held-out fires. The 20% budget is this project's own setting (`docs/model_spec.md`, section 10).

**The test.** Each model is compared with severity only on the 30 fold differences by the corrected resampled t-test (Nadeau & Bengio, 2003), in its form for repeated cross-validation (Bouckaert & Frank, 2004), with a test-to-train ratio of 0.2 counted in clusters. Holm's (1979) adjustment runs over the 15 comparisons of five models on sets A, B and C.

Feature set A, the chosen model with the comparison rows:

| Model on set A | Mean of 30 folds | SD across folds | SE of the mean | Minus severity [95% interval] | p | Holm p (15 comparisons) | Forest fires | Shrubland fires | Within-fire AUC |
|---|---|---|---|---|---|---|---|---|---|
| Severity only | 0.3014 | 0.0604 | 0.0292 |  |  |  | 0.3620 | 0.2288 | 0.7023 |
| Logistic (chosen) | 0.3624 | 0.0603 | 0.0291 | +0.0610 [+0.0256, +0.0964] | 0.001 | 0.021 | 0.3648 | 0.3562 | 0.7745 |
| L2 logistic | 0.3630 | 0.0608 | 0.0294 | +0.0616 [+0.0250, +0.0983] | 0.002 | 0.025 | 0.3655 | 0.3565 | 0.7733 |
| Interaction logistic | 0.3796 | 0.0652 | 0.0315 | +0.0781 [+0.0237, +0.1326] | 0.006 | 0.060 | 0.3678 | 0.3897 | 0.7865 |
| Constrained boosting | 0.3995 | 0.0796 | 0.0384 | +0.0980 [+0.0144, +0.1817] | 0.023 | 0.070 | 0.3691 | 0.4286 | 0.7948 |
| Boosting | 0.3969 | 0.0845 | 0.0408 | +0.0954 [+0.0084, +0.1825] | 0.033 | 0.070 | 0.3696 | 0.4229 | 0.7916 |

Source: `primary.csv`, `fold_sd.csv`.

- On the primary score all 15 comparisons with severity have an unadjusted p of 0.033 or less. After Holm's adjustment five are below 0.05: the logistic on A (0.021) and B (0.025), the L2 logistic on A (0.025) and B (0.027), and the interaction logistic on B (0.048). The other ten lie between 0.060 and 0.070.
- **Other budgets.** The chosen model's gain over severity is +0.0438 at a 10% budget, +0.0610 at 20% and +0.0708 at 30%. Source: `budgets.csv`.
- **Registered scoring beside the corrected scoring.** The model validation corrected two things in the scoring (held-out weights from the training fires only; label cutoffs re-tuned inside the tuning folds). Scored as registered, the logistic's mean is 0.3622 and severity's 0.3016, against 0.3624 and 0.3014 as corrected. Source: `registered_rows.csv`.

**Outcome score.** For the held-out older fires in each fold, the same ranking is scored against actual non-recovery by year 15 instead of the year-3 label. One repeat scores 13,247 labeled points of older fires with a settled year-15 status; 53 settled points are left out for lacking a year-3 index. Source: `report.txt`.

| Model on set A | Mean of 30 folds | Minus severity [95% interval] | p | Holm p (15 comparisons) | Within-fire AUC |
|---|---|---|---|---|---|
| Severity only | 0.2464 |  |  |  | 0.5952 |
| Logistic (chosen) | 0.2818 | +0.0354 [-0.0088, +0.0797] | 0.112 | 0.696 | 0.6085 |
| L2 logistic | 0.2767 | +0.0304 [-0.0089, +0.0697] | 0.125 | 0.696 | 0.6071 |
| Interaction logistic | 0.2851 | +0.0388 [-0.0138, +0.0913] | 0.142 | 0.696 | 0.6160 |
| Constrained boosting | 0.2958 | +0.0494 [-0.0126, +0.1114] | 0.114 | 0.696 | 0.6205 |
| Boosting | 0.2888 | +0.0424 [-0.0187, +0.1036] | 0.167 | 0.696 | 0.6152 |

Source: `outcome.csv`.

The two scores agree on the pick: the same rule read on the outcome score also picks the logistic on set A. They disagree on which models beat severity: five comparisons on the primary score after adjustment, none on the outcome score.

### 7.1 The external test: 20 fires drawn at random, evaluated once

The saved fits were frozen and scored on 20 fires that played no part in any choice, by rules written before any fire was drawn (`docs/external_test_spec.md`). The evaluation ran once. How the fires were drawn, the three amendments and the per-fire table are in `docs/findings.md` (External test). The 20 fires form 17 clusters; one fire has no slow labeled point and no score.

**Primary score, lead over severity alone.** The interval resamples the test clusters (9,999 draws). Pre-set reading: an interval "entirely above zero" is "a gain confirmed", also stated as smaller than, consistent with, or larger than +0.061, and, by amendment 1 of the test's specification, against +0.034, the validation value without the seven recent fires of section 8.1.

| Model on set A | All test fires (19 with a score) | One-sided p | Inside the 36's ecoregions (14) | Without CLOVER, SESNON and ISLAND (16) |
|---|---|---|---|---|
| Logistic (chosen) | +0.0644 [+0.0218, +0.1182] | 0.0002 | +0.0812 [+0.0280, +0.1514] | +0.0338 [+0.0109, +0.0597] |
| Interaction logistic | +0.1197 [+0.0222, +0.2561] | 0.0014 | +0.1646 [+0.0390, +0.3449] | +0.0730 [+0.0047, +0.1905] |
| Constrained boosting | +0.1009 [+0.0152, +0.2160] | 0.0077 | +0.1421 [+0.0368, +0.2924] | +0.0707 [-0.0093, +0.1906] |

- **The pre-set reading is met:** "a gain confirmed", consistent with +0.061 and consistent with +0.034. Severity alone scores 0.3434 and the chosen model 0.4078, and the model is ahead in 16 of 19 fires, CZU AUG LIGHTNING by +0.0001.
- **The lead leans on a few fires** (derived from `j_by_fire.csv` and `predictions.parquet`). The lead is a mean over fires, each counting once. The median per-fire lead is +0.0200; the mean over the 16 fires with 20 or more slow points is +0.0238; and the lead weighted by slow points is +0.0199.
- **Without the three fires flagged before any outcome** (reported only) the lead is +0.0338. By the pre-set reading it is "a gain confirmed", smaller than +0.061 and consistent with +0.034.
- **Mostly in shrubland, little in forest, with no test by vegetation group set in advance** (derived). The lead is +0.0988 over the 9 shrubland fires with a score, +0.0559 without SESNON and +0.0400 without SESNON and DOLAN. Over the 10 forest fires it is +0.0334, and +0.0111 without ISLAND.
- **The location found in validation is not reproduced.** Validation put the gain in recent shrubland (+0.2096; section 8.1). On the test fires the lead is +0.0750 over the 4 recent shrubland fires with a score and +0.1179 over the 5 older ones, +0.0367 without SESNON (derived).
- **The largest leads rest on few slow points:** SESNON +0.4426 on 13 slow points, DOLAN +0.1669 on 4, ISLAND +0.2338 on 35 labeled points. The lead is a mean over fires, so such fires count as much as any other.
- **Recent shrubland** (reported only): +0.0750 over 4 fires with a score, ahead in 3.
- **Little or no gain on the year-15 outcome** (reported only; a point estimate over 10 fires, with no interval), as in validation: over the 10 older test fires severity scores 0.2229 and the chosen model 0.2248, a lead of +0.0019, ahead in 5 fires. The interaction logistic leads by +0.0108 and constrained boosting by +0.0658.

Source: `data/results_external/external_test_2026-11-21/results/evaluation/` (`j_lead.csv`, `j_by_fire.csv`, `k_recent_shrubland.csv`, `n_outcome.csv`).

## 8. Checks

### 8.1 Do a few fires carry the lead, and where is it?

| Model on set A | Fires ahead of severity | Mean lead over fires | Lead with one fire left out | Lead without BOBCAT, WALKER, THOMAS | Lead over older fires | Lead over recent fires |
|---|---|---|---|---|---|---|
| Logistic (chosen) | 26 of 36 | +0.0573 | +0.0474 (without BOBCAT) to +0.0618 (without HONEYDEW) | +0.0475 (p 0.002) | +0.0183 (p 0.292) | +0.1042 (p 0.002) |
| Interaction logistic | 27 of 36 | +0.0741 | +0.0603 (without BOBCAT) to +0.0777 (without HONEYDEW) | +0.0536 (p 0.018) | +0.0452 (p 0.057) | +0.1127 (p 0.017) |
| Constrained boosting | 29 of 36 | +0.0942 | +0.0788 (without BOBCAT) to +0.0981 (without CORRAL) | +0.0588 (p 0.035) | +0.0808 (p 0.069) | +0.1165 (p 0.037) |

Source: `lead_by_fire.csv`, `without_three_fires.csv`, `older_recent.csv`. These rows are outside the Holm family.

The chosen model's lead, fire by fire (each fire's score averaged over the five repeats):

| Fires | Number | Severity only | Logistic (chosen) | Mean lead | Fires ahead |
|---|---|---|---|---|---|
| Forest, older | 9 | 0.4354 | 0.4312 | -0.0042 | 5 |
| Forest, recent | 10 | 0.2950 | 0.3047 | +0.0097 | 7 |
| Shrubland, older | 9 | 0.2180 | 0.2544 | +0.0364 | 6 |
| Shrubland, recent | 8 | 0.2494 | 0.4590 | +0.2096 | 8 |

Source: `lead_by_group.csv`.

The lead does not rest on a few fires: it holds with any one fire left out and without the three fires named in the earlier card. It does rest on one kind of fire, the recent shrubland fires.

**Without the seven recent fires that fail the older fires' written screens** (exploratory, added after the results were seen; `docs/without_seven_spec.md`). The seven are ALAMO, THOMAS, APPLE, RANCH, LAKE, CARR and COUNTY. They were chosen with the other recent fires before the written screens existed (`docs/findings.md`, Limits). The overall lead was recomputed from the saved held-out predictions without the seven's test points, with the registered ratio in the corrected t-test. The models were still trained on the seven; only the scoring leaves them out.

| Model on set A | Overall lead, all 36 fires | Overall lead, without the seven |
|---|---|---|
| Logistic (chosen) | +0.0610 [+0.0256, +0.0964], p 0.001 | +0.0342 [-0.0091, +0.0774], p 0.117 |
| Interaction logistic | +0.0781 [+0.0237, +0.1326], p 0.006 | +0.0594 [+0.0032, +0.1155], p 0.039 |
| Constrained boosting | +0.0980 [+0.0144, +0.1817], p 0.023 | +0.0749 [-0.0117, +0.1615], p 0.088 |

In validation the gain is in recent shrubland, and the overall figure depends on the sample's mix of fires; the external test did not reproduce the location (section 7.1):
- Six of the seven are recent shrubland fires. The chosen model's leads in them run from +0.1291 (ALAMO) to +0.2432 (COUNTY).
- Every recent shrubland fire is ahead of severity under all three models. BOBCAT is ahead by the most, +0.4063 for the chosen model.

Source: `without_seven/model.csv`, `without_seven/recent_shrubland_by_fire.csv`.

### 8.2 Other definitions of "slow"

The logistic on set A against severity only, each label refitted in the 30 folds; stable points are scored from the main fits:

| Label | Severity only | Logistic on A | Difference [95% interval] | p |
|---|---|---|---|---|
| Main label | 0.3014 | 0.3624 | +0.0610 [+0.0256, +0.0964] | 0.001 |
| Main label, stable points only (not strictly held out; section 4) | 0.3404 | 0.4070 | +0.0666 [+0.0338, +0.0995] | <0.001 |
| Best cutoff, without the one-standard-error step | 0.2579 | 0.2758 | +0.0179 [-0.0003, +0.0361] | 0.053 |
| Below the fire's own threshold | 0.2243 | 0.2226 | -0.0016 [-0.0092, +0.0060] | 0.662 |
| The same rule on NDVI | 0.3272 | 0.3166 | -0.0105 [-0.0228, +0.0017] | 0.089 |

Source: `label_checks.csv`.

The gain vanishing under the own-threshold and NDVI labels fits the model partly learning where the NBR-ratio label is unstable (section 4). Under the NDVI label none of the five models is distinguishable from severity: their differences run from -0.0105 to +0.0034. The two labels disagree most in shrubland: 0.0922 of the shrubland burned area is slow under both labels, 0.0281 under NBR only and 0.1521 under NDVI only. Source: `ndvi_models.csv`, `label_2x2.csv`.

### 8.3 Five checks of the first model run, rerun for the chosen model

The definitions are in `docs/model_spec.md`, section 12.2. Each split is tuned, fitted and scored like a fold of the validation, and severity only is fitted beside the models as the reference. A single split has no fold-to-fold spread, so these rows carry no test.

**Fit on older fires and score on recent fires; leave one region out.**

| Held-out fires | Fires scored | Severity only | Logistic (chosen) | Chosen minus severity | Fires ahead | Same fires in the 30 folds: chosen minus severity | Interaction logistic minus severity | Constrained boosting minus severity |
|---|---|---|---|---|---|---|---|---|
| The 18 recent fires (fit on the 18 older fires) | 18 | 0.2439 | 0.3646 | +0.1207 | 18 | +0.0986 | empty (note 1) | empty (note 1) |
| Central foothills and coast ranges, 5 fires | 5 | 0.2264 | 0.3253 | +0.0989 | 4 | +0.0841 | +0.1082 | +0.1381 |
| North, 10 fires | 10 | 0.4167 | 0.4177 | +0.0011 | 3 | +0.0054 | -0.0061 | +0.0186 |
| Sierra Nevada, 9 fires | 9 | 0.3464 | 0.3596 | +0.0133 | 6 | +0.0171 | +0.0141 | +0.0164 |
| Southern California, 12 fires, scored on a much rarer label (note 2) | 11 | 0.1420 | 0.4917 | +0.3497 (note 2) | 10 | +0.1196 | empty (note 1) | empty (note 1) |
| Mean over the three regions where every model ran |  | 0.3298 | 0.3676 | +0.0377 |  | +0.0355 | +0.0387 | +0.0577 |

Source: `checks/split_scores.csv`, `checks/region_mean.csv`.

- **Note 1, the four empty cells.** The interaction logistic and constrained boosting are tuned on five inner splits of a split's training fires, and each inner split refits the censoring models on its own training fires. In these two splits one inner split cannot be built: the registered censoring model has an ownership group with point-years and no censoring event among that inner split's training fires, so it does not converge. I decided that the cells stay empty rather than change the tuning or the censoring model for them. The chosen model has no tuning and ran in every split. The same note is in the `not_run` column of `checks/split_scores.csv`; see also `checks/split_cutoffs.csv` and `docs/model_spec.md`, section 12.
- **Note 2, Southern California.** With this region held out, the shrubland cutoff is tuned on the 3 older shrubland clusters left in training and comes out at -0.15, against 0.15 on all fires. Under that cutoff few of the region's shrubland points are slow (0.0026 of the burned area in WITCH, 0.0035 in HOLY, 0.0038 in THOMAS, none in WILLIAMS, which therefore has no score). The lead in this row is measured on that much rarer label and is not comparable with the other rows. For the same reason no mean over all four regions is quoted here; it is in `checks/region_mean.csv`.

- **Older to recent.** Fitted on the 18 older fires alone, the chosen model is ahead of severity in all 18 recent fires. Its lead is +0.0415 over the 10 recent forest fires and +0.2197 over the 8 recent shrubland fires.
- **By region, the lead follows the vegetation.** The regions are groups of EPA Level III ecoregions (Omernik & Griffith, 2014). The Central region's fires are all shrubland fires and Southern California's are 11 shrubland fires and 1 forest fire; the Sierra Nevada's are all forest fires and the North's are 9 forest fires and 1 shrubland fire (`model_regions.csv`). With a forest region held out the chosen model's lead is +0.0011 (North) and +0.0133 (Sierra Nevada).
- **Southern California held out is a weak test,** for the reason in note 2.

The cutoffs each split tuned, with the number of clusters behind each:

| Split | Forest cutoff | Clusters | Shrubland cutoff | Clusters |
|---|---|---|---|---|
| All 36 fires (section 4) | 0.61 | 9 | 0.15 | 9 |
| Fit on older fires | 0.61 | 9 | 0.15 | 9 |
| Central held out | 0.60 | 9 | 0.06 | 6 |
| North held out | 0.56 | 4 | 0.05 | 9 |
| Sierra Nevada held out | 0.59 | 5 | 0.05 | 9 |
| Southern California held out | 0.60 | 9 | -0.15 | 3 |

Source: `checks/split_cutoffs.csv`, `model_cutoffs_full.csv`.

**Random five folds on points.** Shuffled folds of the labeled points that ignore fires, so every fire has points on both sides. If the model were learning each fire's own pattern from neighbouring points, these folds would score higher than folds that hold whole clusters out.

| Model on set A | Mean of 5 random folds | Mean of the 30 folds of whole clusters | Gap, random minus whole clusters |
|---|---|---|---|
| Severity only | 0.2974 | 0.3014 | -0.0040 |
| Logistic (chosen) | 0.3611 | 0.3624 | -0.0014 |
| Interaction logistic | 0.3770 | 0.3796 | -0.0025 |
| Constrained boosting | 0.4168 | 0.3995 | +0.0173 |

Source: `checks/random_gap.csv`. No test is made on these rows.

The chosen model scores the same either way. Constrained boosting scores 0.0173 higher when it has seen other points of the same fire.

## 9. Calibration

The label is regressed on the log-odds of the held-out predicted risk. A slope of 1 and an intercept of 0 mean the risks are right as they stand. Fire by fire, each fire's value is its median over the five repeats.

| Model | Pooled intercept | Pooled slope | Slope across fires: lowest; quartiles; highest | Intercept across fires: lowest; quartiles; highest | Fires with a fit |
|---|---|---|---|---|---|
| Severity only | -0.0278 | 0.643 | -0.54; 0.59, 1.29, 1.81; 4.69 | -4.44; -1.58, -0.23, +1.02; +2.45 | 36 |
| Logistic (chosen) | +0.0282 | 0.964 | 0.04; 0.69, 0.97, 1.20; 2.21 | -2.61; -0.81, +0.11, +0.48; +1.60 | 36 |
| Interaction logistic | +0.0326 | 1.031 | 0.08; 0.86, 1.22, 1.56; 2.50 | -2.36; -0.71, +0.11, +0.43; +1.51 | 36 |
| Constrained boosting | +0.0651 | 0.932 | 0.39; 0.81, 1.03, 1.21; 1.66 | -2.00; -0.57, +0.02, +0.59; +1.45 | 36 |

Source: `calibration.csv`.

Pooled over all held-out fires, in ten groups of equal weight ordered by predicted risk, the chosen model's mean predicted risk and the observed slow share are:

| Tenth of weight, by predicted risk | Mean predicted risk | Observed slow share |
|---|---|---|
| 1 | 0.007 | 0.011 |
| 2 | 0.033 | 0.049 |
| 3 | 0.082 | 0.091 |
| 4 | 0.146 | 0.133 |
| 5 | 0.231 | 0.215 |
| 6 | 0.385 | 0.395 |
| 7 | 0.594 | 0.618 |
| 8 | 0.742 | 0.782 |
| 9 | 0.845 | 0.830 |
| 10 | 0.940 | 0.916 |

Source: `reliability.csv`.

Pooled, predicted and observed stay within 0.04 of each other. Within a single fire the level can be far off: for the chosen model the intercept is beyond 1 in absolute value in 9 of the 36 fires, 1 forest fire and 8 shrubland fires (computed from `calibration_by_fire.csv`). Use the predictions to rank points inside a fire.

## 10. What the model relies on

**Permutation importance** (Breiman, 2001) is the drop in the held-out primary score when a feature is shuffled: the mean over the 30 folds, with 10 shuffles per fold. A point-level feature is shuffled within each held-out fire; the two fire-level features are shuffled across a fold's held-out fires. Severity's three indicators move together. The validation did not save its fitted models, so each fold's model was fitted again with the setting its saved fit chose; all 90 refits reproduce the saved held-out predictions exactly (`checks/checks_report.txt`).

| Feature | Shuffled | Chosen: all fires | Chosen: forest | Chosen: shrubland | Interaction logistic: all | forest | shrubland | Constrained boosting: all | forest | shrubland |
|---|---|---|---|---|---|---|---|---|---|---|
| Severity class | within each fire | +0.1144 | +0.1501 | +0.0706 | +0.1230 | +0.1524 | +0.0863 | +0.1291 | +0.1588 | +0.0918 |
| Baseline NDVI | within each fire | +0.0646 | +0.0195 | +0.1151 | +0.0771 | +0.0153 | +0.1468 | +0.0802 | +0.0128 | +0.1556 |
| Elevation | within each fire | +0.0051 | +0.0035 | +0.0079 | +0.0070 | +0.0032 | +0.0111 | +0.0288 | +0.0050 | +0.0557 |
| Slope | within each fire | +0.0032 | -0.0008 | +0.0070 | +0.0056 | -0.0013 | +0.0114 | +0.0016 | +0.0004 | +0.0022 |
| Northness | within each fire | -0.0007 | +0.0004 | -0.0021 | -0.0044 | -0.0009 | -0.0081 | +0.0035 | -0.0001 | +0.0079 |
| Distance to edge | within each fire | -0.0010 | -0.0003 | -0.0014 | +0.0006 | -0.0005 | +0.0011 | -0.0014 | -0.0013 | -0.0011 |
| Forest or shrubland fire | across fires | 0.0000 | 0.0000 | 0.0000 | +0.0179 | +0.0164 | +0.0215 | +0.0310 | +0.0108 | +0.0566 |
| Log fire acres | across fires | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0006 | +0.0006 | +0.0004 |

Source: `checks/importance.csv`.

- **The chosen model ranks the points of a fire by severity and baseline NDVI.** In forest fires it is mostly severity (0.1501 against 0.0195 for baseline NDVI). In shrubland fires baseline NDVI matters more than severity (0.1151 against 0.0706).
- **The two fire-level columns cannot change a ranking inside a fire in the chosen model.** A logistic regression without interactions adds the same amount to every point of a fire, so their importance is zero by construction. They only move the level of the predicted risk, which is not what the score measures.
- Elevation, slope, northness and distance to the edge each move the chosen model's score by less than 0.01.

**Partial dependence** is the weighted mean predicted risk over the held-out points when a feature is set to one value for every point, averaged over the 30 folds. For the chosen model and severity class:

| Held-out fires | Class 1 | Class 2 | Class 3 | Class 4 |
|---|---|---|---|---|
| All | 0.0506 | 0.2643 | 0.4862 | 0.6471 |
| Forest | 0.0840 | 0.4156 | 0.7044 | 0.8574 |
| Shrubland | 0.0056 | 0.0534 | 0.1768 | 0.3496 |

Source: `checks/partial_dependence.csv`.

For distance to the fire's edge the chosen model is flat: from 70 m to 10,096 m the mean predicted risk stays between 0.4117 and 0.4132 over all held-out fires.

**Baseline NDVI** (added after the results were seen, as the second most important feature). Read at 25 values, the weighted quantiles from the 2nd to the 98th percentile of the labeled points' baseline NDVI; five of them are shown for the chosen model:

| Baseline NDVI set to | All held-out fires | Forest fires | Shrubland fires |
|---|---|---|---|
| 0.34 (2nd percentile) | 0.6754 | 0.8898 | 0.3512 |
| 0.54 (26th percentile) | 0.5184 | 0.7575 | 0.1566 |
| 0.65 (50th percentile) | 0.4234 | 0.6448 | 0.0879 |
| 0.77 (74th percentile) | 0.3290 | 0.5148 | 0.0471 |
| 0.87 (98th percentile) | 0.2458 | 0.3907 | 0.0257 |

Source: `checks/partial_dependence.csv`.

Predicted risk falls as baseline NDVI rises, in forest and in shrubland fires. The two comparison models show the same direction between the two ends of the range: the interaction logistic from 0.6419 to 0.2714 over all held-out fires and from 0.3248 to 0.0340 in shrubland fires; constrained boosting from 0.5904 to 0.2545 over all held-out fires and from 0.3462 to 0.0797 in shrubland fires.

For the other columns the direction is read from the final fit's coefficients (section 11): the coefficient of elevation is positive and that of the forest indicator is positive; the coefficients of slope, northness, distance to the edge and log acres are small.

## 11. The saved final fit

- **What it is.** The chosen model fitted on all 36 fires: 27,929 labeled points, 10,880 of them slow, with the cutoffs of section 4 (forest 0.61, shrubland 0.15). Source: `final_fit/final_fit_recipe.json`.
- **Not scored.** No performance number comes from this fit. Every performance number on this card comes from held-out fires.
- **The chosen model's files,** in `data/results_v2/model/final_fit/`: `final_fit.joblib` (the fitted model with its columns, recipe and cutoffs), `final_fit_numbers.csv` (the table below at full precision), `final_fit_recipe.json`, `manifest.json` (commit, package versions, checksums).
- **By hand.** For each column subtract the mean and divide by the standard deviation, multiply by the coefficient, add the products to the intercept, and apply 1 / (1 + e^-x). This reproduces the saved model's predictions to 1e-12 (`model/final_fit.py`, `tests/test_model_final_fit.py`).

| Term | Mean | Standard deviation | Coefficient on the standardized value |
|---|---|---|---|
| intercept |  |  | -0.9404 |
| sev2 | 0.2337 | 0.4232 | +1.0528 |
| sev3 | 0.2692 | 0.4436 | +1.7998 |
| sev4 | 0.2916 | 0.4545 | +2.3598 |
| elevation_m | 1272.1848 | 554.5145 | +0.4001 |
| slope_deg | 21.1093 | 9.9338 | -0.1065 |
| northness | 0.0322 | 0.2832 | -0.0055 |
| dist_to_edge_m | 1631.3749 | 1732.0821 | -0.0018 |
| baseline_ndvi | 0.6478 | 0.1560 | -1.0780 |
| log_acres | 10.6816 | 1.1761 | +0.0266 |
| forest | 0.6035 | 0.4892 | +1.7813 |

Source: `final_fit/final_fit_numbers.csv`. The coefficients describe associations in these 36 fires. They are not estimates of cause.

**The two comparison models.** Final fits of the interaction logistic and constrained boosting on set A are saved beside the chosen model's, so that the external test can report them as comparisons (my decision). They are comparison models, not the chosen model. Like the chosen model's fit, they are fitted on the 27,929 labeled points of all 36 fires and are not scored on them.

| Comparison model | Setting chosen by the tuning | Inner score of that setting | Files in `final_fit/` |
|---|---|---|---|
| Interaction logistic | penalty strength `C=0.0316228` | 0.3841 | `final_fit_logistic_x.joblib`, `final_fit_logistic_x_numbers.csv`, `final_fit_logistic_x_tuning.csv`, `final_fit_logistic_x_recipe.json` |
| Constrained boosting | 500 iterations, 15 leaves, at least 200 points per leaf, L2 penalty 1, learning rate 0.03 | 0.4111 | `final_fit_hgb_mono.joblib`, `final_fit_hgb_mono_tuning.csv`, `final_fit_hgb_mono_recipe.json` |

Source: `final_fit/final_fit_logistic_x_tuning.csv`, `final_fit/final_fit_hgb_mono_tuning.csv`, `final_fit/manifest_comparison.json`.

- **How they were tuned.** With the validation's own tuning, applied to all 36 fires: the registered grids, the registered five inner folds of the 33 clusters, ties to the simpler setting, and each inner split with its own label step (`docs/model_spec.md`, section 12). All five inner splits could be built, so the censoring problem of section 8.3 does not arise here.
- **Each model's row** is rebuilt from the ten columns of set A by a rule saved with the fit: the interaction logistic adds each point-level column times the forest indicator; constrained boosting takes severity as one ordered value from 1 to 4. The interaction logistic's numbers reproduce its predictions by hand to 1e-12. The saved boosting fit never lowers a labeled point's predicted risk when its severity class is raised.
- **Why not the registered tuning.** Under the registered tuning of `docs/model_spec.md`, section 6 (the full-data labels and weights in every inner split), the settings chosen would differ: `C=0.00316228` for the interaction logistic, and 200 iterations with at least 500 points per leaf for constrained boosting. I decided that the final fits use the validation's tuning: the registered tuning lets the inner validation fires help set the cutoff they are judged by, the leak that my earlier fix of the inner-fold cutoffs removed (`docs/model_spec.md`, section 6). The inner scores under the registered tuning stay in the tuning files as a diagnostic. No fit is saved under that tuning.

## 12. Limits

- **A close call.** The pick clears the bar by 0.0014, the paired form of the rule picks the interaction logistic, and on feature set B or C the same step would land on the interaction logistic (section 2).
- **Not confirmed on the year-15 outcome.** No model beats severity on actual non-recovery by year 15 after Holm's adjustment (section 7).
- **One kind of fire.** In validation the gain is in recent shrubland; the external test did not reproduce that location (section 7.1). Over older fires the chosen model cannot be told from severity (+0.0183, p 0.292). In forest the models gain little: +0.0415 over the recent forest fires when fitted on the older ones (section 8.3), and +0.0334 at the external test's forest fires, +0.0111 without ISLAND. The overall figure therefore depends on the sample's mix of fires: without the seven recent fires that fail the older screens, it is +0.0342 (-0.0091 to +0.0774) (sections 2 and 8.1).
- **Depends on the definition of "slow".** The lead holds on stable points, shrinks under the best cutoff without the one-standard-error step, and is absent under the own-threshold label and the NDVI label (section 8.2).
- **About a fifth of the labels are unstable** by burned area (0.2226), more in shrubland (0.2528) than in forest (0.1988), and the chosen shrubland cutoff moves across the split checks: 0.05 to 0.16, and -0.15 with Southern California held out (sections 4 and 8.3).
- **The external lead leans on a few fires.** The median per-fire lead is +0.0200, against the mean's +0.0644 (section 7.1).
- **The recent fires' labels cannot be checked yet.** They use cutoffs learned on the older fires, and no recent fire has reached year 15 (section 4).
- **Not probabilities for a single fire.** Calibration holds pooled and not fire by fire (section 9).
- **One external test fire is part of a training fire's complex.** LIME COMPLEX (TELEPHONE), a test fire, and LIME COMPLEX (LIME), one of the 36, are parts of one complex that ignited on June 20, 2008. They are separate under the test's exclusion rule: their perimeters are 16.9 km apart and their 5 km areas 6.9 km apart, and they share no land. But they share year, weather and region (section 7.1; `docs/findings.md`, Limits of the external test).
- **36 fires in 33 clusters.** The intervals are wide; the fold-to-fold standard deviation of every model's score, 0.060 to 0.085, is larger than the differences between the non-severity models (sections 6 and 7).
- **The 20% budget is a setting of this project,** not a tested optimum; gains at 10% and 30% are in section 7.
- **Transfer follows the vegetation.** With a forest region held out the chosen model's lead is +0.0011 (North) and +0.0133 (Sierra Nevada) (section 8.3).
- **The label carries the recovery rule's caveats, and severity's link to it is partly built in,** because severity and the label both come from NBR (section 4).
- **What NBR sees.** NBR may not tell regrowing forest from shrubs: in severely burned conifer forest in the Blue Mountains of Oregon and Washington, outside California, a fast NBR recovery went with shrub cover more than with young conifers (Celebrezze et al., 2024).
- **The split checks are incomplete for the comparison models.** Four cells are left empty because a censoring model cannot be fitted in one inner tuning split (note 1 of section 8.3), and the Southern California split scores a much rarer label (note 2 of section 8.3).

## 13. Files

| What | Where |
|---|---|
| Specification, with its later additions | `docs/model_spec.md` |
| The external test: specification with its three amendments; results | `docs/external_test_spec.md`; `data/results_external/external_test_2026-11-21/results/evaluation/` |
| Log of decisions, departures and corrections | `docs/deviations.md` |
| Validation tables | `data/results_v2/model/`: `primary.csv`, `outcome.csv`, `choice.csv`, `step_two_by_set.csv`, `fold_sd.csv`, `fold_sd_pairs.csv`, `budgets.csv`, `registered_rows.csv`, `label_checks.csv`, `ndvi_models.csv`, `label_2x2.csv`, `feature_auc.csv`, `by_fire.csv`, `lead_by_fire.csv`, `lead_by_group.csv`, `without_three_fires.csv`, `older_recent.csv`, `calibration.csv`, `calibration_by_fire.csv`, `reliability.csv`, `fold_scores.csv`, `report.txt` |
| The five checks of section 8.3 and section 10 | `data/results_v2/model/checks/` |
| Final fits: the chosen model, and the two comparison models | `data/results_v2/model/final_fit/` |
| References | `docs/references_checked.md` (the checked list; section 15) |
| Labels, cutoffs, folds, regions, predictor sources | `model_labels.csv`, `label_shares.csv`, `model_cutoffs_full.csv`, `model_folds.csv`, `model_regions.csv`, `predictor_sources.csv` in `data/results_v2/model/` |
| Code | `model/` (validation `validate_v2.py`, report `report_v2.py`, final fit `final_fit.py`, checks `checks_v2.py`) |
| Tests | `tests/test_model_*.py` |

## 14. Statements waiting for a checked reference

The two MTBS statements once listed here (that severity classes are drawn from the drop in NBR, and that class 1 is "unburned to low") now cite Eidenshink et al. (2007); the class wording matches the severity mosaics' metadata. They are off this list. So is the statement that NBR cannot tell a returning forest from the shrub that replaces it: section 12 now states a weaker form, with a reference (Celebrezze et al., 2024).

The earlier card made the statements below. None has a source in the checked reference list, so none is repeated here. The list itself names the first as having no source.

- That replanting usually happens 1 to 3 years after a fire.
- That severity is the rule of thumb managers already use.
- That MTBS severity maps come from imagery taken in the next growing season.
- That a random ranking scores 0.20 at a 20% budget. This follows from the score's definition and is not a measured number; I have not yet decided whether to state it.
- That a land manager has a fixed treatment budget of 20% of the burned area. The 20% is kept only as this project's setting.

## 15. References

From the checked reference list, `docs/references_checked.md`, as written there.

**Methods and papers**

- Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*, Lecture Notes in Computer Science 3056 (pp. 3–12). Springer.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth.
- Celebrezze, J. V., Franz, M. C., Andrus, R. A., Stahl, A. T., Steen-Adams, M., & Meddens, A. J. H. (2024). A fast spectral recovery does not necessarily indicate post-fire forest recovery. *Fire Ecology*, 20, 54. https://doi.org/10.1186/s42408-024-00288-6
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Key, C. H., & Benson, N. C. (2006). Landscape assessment (LA): Sampling and analysis methods. In D. C. Lutes et al. (Eds.), *FIREMON: Fire Effects Monitoring and Inventory System* (Gen. Tech. Rep. RMRS-GTR-164-CD, pp. LA-1–LA-55). USDA Forest Service, Rocky Mountain Research Station.
- Martín-Ortiz, P., Iranzo, C., Borini Alves, D., Montorio, R., & Pérez-Cabello, F. (2026). Effect of baseline definition on post-fire resilience metrics derived from Landsat time series in *Pinus halepensis*. *Remote Sensing*, 18(9), 1352. https://doi.org/10.3390/rs18091352
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281. https://doi.org/10.1023/A:1024068626366
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Robins, J. M., & Finkelstein, D. M. (2000). Correcting for noncompliance and dependent censoring in an AIDS clinical trial with inverse probability of censoring weighted (IPCW) log-rank tests. *Biometrics*, 56(3), 779–788. https://doi.org/10.1111/j.0006-341X.2000.00779.x
- Rouse, J. W., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation systems in the Great Plains with ERTS. In *Third Earth Resources Technology Satellite-1 Symposium* (NASA SP-351, Vol. 1, pp. 309–317). NASA.

**Data products**, each completed from the version and dates recorded in the project (my original project plan, kept outside the repository; the manifests in `data/raw/`; `data/results_v2/model/predictor_sources.csv`):

- Monitoring Trends in Burn Severity (MTBS), USDA Forest Service, Earth Engine copy: burned area boundaries `USFS/GTAC/MTBS/burned_area_boundaries/v1`, read Oct 21, 2026 (the 18 recent fires' land cover), Oct 28 to 29 (the older candidate pool and the 18 recent fires' reburn shares), Nov 7 (the California layer, the sampling areas and the points) and Nov 21 (the external test); annual burn severity mosaics `USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1`, band Severity, 30 m, collection updated 2026-07-07, measured for the candidates and the 18 recent fires Oct 29, sampled at the points Nov 7, read again Nov 17, and for the external test Nov 21, 2026 (sources in `docs/findings.md`, References). Class names from the mosaics' metadata (`Severity_class_names`): 1 Unburned to Low, 2 Low, 3 Moderate, 4 High. Reference: Eidenshink, J., Schwind, B., Brewer, K., Zhu, Z.-L., Quayle, B., & Howard, S. (2007). A project for monitoring trends in burn severity. *Fire Ecology*, 3(1), 3–21. https://doi.org/10.4996/fireecology.0301003
- U.S. Geological Survey. Landsat Collection 2 Level-2 Science Products, Tier 1, Landsat 5, 7, 8 and 9 (Earth Engine `LANDSAT/LT05/C02/T1_L2`, `LANDSAT/LE07/C02/T1_L2`, `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2`), and Collection 2 Level-1 Tier 1 angle bands (`LANDSAT/LT05/C02/T1`, `LANDSAT/LE07/C02/T1`, `LANDSAT/LC08/C02/T1`, `LANDSAT/LC09/C02/T1`). Read Nov 8 to 16, 2026: summer composites Nov 8, per-satellite pairs for the calibration and checks Nov 10 to 12, every clear scene with its angles Nov 13 to 16. Scale and offset from https://usgs.gov/faqs/how-do-i-use-scale-factor-landsat-level-2-science-products. Product guides: Landsat 4-7 Collection 2 Level 2 Science Product Guide; Landsat 8-9 Collection 2 Level 2 Science Product Guide.
- SRTM elevation, Earth Engine `USGS/SRTMGL1_003`, with slope and aspect from `ee.Terrain.products`; read Nov 7, 2026. Reference: Farr, T. G., et al. (2007). The Shuttle Radar Topography Mission. *Reviews of Geophysics*, 45(2), RG2004. https://doi.org/10.1029/2005RG000183
- USGS / MRLC NLCD 2019 data release, Earth Engine `USGS/NLCD_RELEASES/2019_REL/NLCD`, layers 2001 (older fires) and 2016 (recent fires); read Nov 6 to 7, 2026.
- gridMET, Earth Engine `IDAHO_EPSCOR/GRIDMET`, daily precipitation and minimum and maximum temperature, 1990-10-01 to 2026-09-30: one cell at each fire's centre read Nov 8, 2026 (for five fires the cell next to the one that holds the centroid); every cell touching each perimeter read Nov 16 to 17, 2026. Reference: Abatzoglou, J. T. (2013). Development of gridded surface meteorological data for ecological applications and modelling. *International Journal of Climatology*, 33(1), 121–131. https://doi.org/10.1002/joc.3413
- PRISM Climate Group, Oregon State University, https://prism.oregonstate.edu. 1991-2020 monthly normals, Earth Engine `OREGONSTATE/PRISM/Norm91m`, images 202001 to 202012, bands ppt and tmean; collection updated 2025-09-26; read Nov 17, 2026.
- CSRL soil properties, 800 m, water storage: Earth Engine community catalog `projects/sat-io/open-datasets/CSRL_soil_properties/physical/water_storage`, band b1; catalog date Oct 1, 2020, asset updated 2021-07-21; read Nov 18, 2026. Units not stated by the asset or the catalog. Reference: Walkinshaw, M., O'Geen, A. T., & Beaudette, D. E. (2020). Soil Properties. California Soil Resource Lab. https://casoilresource.lawr.ucdavis.edu/soil-properties/ (aggregated from USDA-NCSS soil survey data, SSURGO backfilled with STATSGO)
- U.S. EPA Level III ecoregions of the conterminous United States, without state boundaries, https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/us/us_eco_l3.zip (linked from https://www.epa.gov/eco-research/level-iii-and-iv-ecoregions-continental-united-states); downloaded 2026-11-09. Reference: Omernik, J. M., & Griffith, G. E. (2014). Ecoregions of the conterminous United States: Evolution of a hierarchical spatial framework. *Environmental Management*, 54(6), 1249–1266. https://doi.org/10.1007/s00267-014-0364-1
- Google Earth Engine. Reference: Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031

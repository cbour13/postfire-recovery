# Model card: risk of slow vegetation recovery after a California wildfire

## What the model is for

The model ranks the points of one burned area by their risk of slow vegetation recovery. It uses only what is known within about a year of the fire. The aim is to help a land manager with a fixed treatment budget, assumed here to be 20% of the fire's burned area, start where natural recovery is least likely. MTBS severity maps come from imagery taken in the next growing season, and replanting usually happens 1 to 3 years after a fire, so the inputs exist in time.

It is not for:

- **Comparing fires with each other, or reading a risk as an absolute probability.** Calibration differs a lot from fire to fire (see "Calibration").
- **Forest fires where severity is already used.** In forest it ranks no better than severity alone.
- **Explaining causes.** Every relation here is an association. Severity follows fuel, weather and terrain, which also shape recovery.
- **Fires outside the training data:** fires outside California, outside the years covered, or without an MTBS severity map.

## Training data

- **Fires.** 36 California fires mapped by MTBS:
  - 18 older fires, burned 2002 to 2010, and 18 recent fires, burned 2017 to 2020.
  - 19 forest fires and 17 shrubland fires. The older fires split 9 forest and 9 shrubland, the recent fires 10 and 8.
- **Clusters.** The 36 fires form 33 inference clusters. CARR, HIRZ and DELTA (2018) form one cluster, APPLE and EL DORADO (2020) another, and every other fire is its own. Every split keeps a cluster whole.
- **Points.** 27,930 labeled points: 16,858 forest and 11,072 shrubland. Points were sampled by severity class within each fire.
- **Weights.** Each point is weighted by the burned area it stands for, times the inverse probability of being observed (not censored) at year 3. Scores therefore describe burned area, not the sample.
- **Regions.** EPA Level III ecoregions, grouped:

  | Region | Fires |
  |---|---|
  | North | 10 |
  | Sierra | 9 |
  | Central foothills and coast ranges | 5 |
  | Southern California | 12 |

## The label: what "slow" means

A point's recovery index (RI) compares its NBR with its pre-fire level, relative to unburned control land in the same year. RI = 1 means the point is back to its pre-fire level.

A point is **slow** when its RI three years after the fire is below a cutoff, set separately for forest and shrubland. The cutoff is found in two steps:

1. Find the cutoff that best separates points that had or had not recovered by year 15 in the older fires (Youden's J).
2. Move down to the lowest cutoff whose J is within one standard error of the best. A lower cutoff labels fewer points slow, so this is the conservative choice.

The search runs from -1.00 to 1.20 in steps of 0.01.

| Vegetation | Best cutoff | Chosen cutoff | Area-weighted share slow |
|---|---|---|---|
| Forest | 0.78 | 0.60 | 0.61 |
| Shrubland | 0.41 | 0.10 | 0.11 |

In every test, the cutoff is re-chosen from the training fires only. Recent fires have not reached year 15, so they are labeled with the cutoff learned from the older fires.

## Features

Known within about a year of the fire (version A, used by the model):

- MTBS severity class 1 to 4, entered as three indicators with class 1 as the reference
- elevation, slope and northness
- distance to the fire's edge
- pre-fire (baseline) NDVI
- fire size, as the natural log of acres (the same for every point in a fire)
- forest or shrubland fire (the same for every point in a fire)

Version B adds rain in years 1 and 2 after the fire. That isn't known when the decision is made, so version B is reported as a check only.

## The model and how it was chosen

Four models were compared on the same folds:

1. **Severity only:** a logistic regression on the severity classes, the rule of thumb managers already use.
2. **Logistic regression** on all features.
3. **L2-penalized logistic regression.**
4. **Gradient boosting:** scikit-learn's HistGradientBoostingClassifier.

The tuned settings were the L2 strength, and for gradient boosting 72 combinations of iterations, leaves, minimum leaf size, L2 penalty and learning rate. They were tuned inside each fold's training fires, with the inner folds also grouped by fire.

**The rule:** present the simplest model whose mean held-out score is within one corrected standard error of the best.
- Gradient boosting had the best mean, 0.409. The corrected standard error of that mean is 0.038, so the bar was 0.370.
- Logistic regression scored 0.367, just short of the bar. So the model is **gradient boosting**.
- The margin is narrow. Logistic regression is the steadier alternative (see the next two sections).

No single fitted model is shipped yet. Every number below describes the procedure: tune and fit on the training fires, then score on fires held out from both. `data/results/model_predictions.csv` holds each point's held-out predictions, averaged over 5 repeats.

## How it was tested

- **Folds.** Grouped and stratified folds (StratifiedGroupKFold): 6 folds by inference cluster, repeated 5 times with seeds 42 to 46, for 30 folds in all. They are balanced across older and recent fires and across forest and shrubland. Each test fold holds 5 or 6 clusters the model never saw: not in tuning, and not in setting the label cutoff.
- **Main score: recall at a 20% budget.** In each held-out fire:
  1. Rank the points by predicted risk.
  2. Treat the top 20% of the fire's burned area.
  3. Record the share of the fire's slow area that this catches.

  The score is the average over fires. A random ranking scores 0.20.

## Held-out performance

Recall at a 20% budget, mean ± SD over the 30 folds:

| Model | All fires | Forest | Shrubland |
|---|---|---|---|
| Severity only | 0.289 ± 0.069 | 0.363 ± 0.073 | 0.204 ± 0.077 |
| Logistic | 0.367 ± 0.061 | 0.370 ± 0.082 | 0.359 ± 0.075 |
| L2 logistic | 0.365 ± 0.061 | 0.371 ± 0.082 | 0.353 ± 0.072 |
| Gradient boosting | 0.409 ± 0.079 | 0.371 ± 0.083 | 0.440 ± 0.143 |

Other held-out scores, all area-weighted:

| Score | Model | All fires | Forest | Shrubland |
|---|---|---|---|---|
| Within-fire ROC AUC | Gradient boosting | 0.797 | 0.841 | 0.743 |
| Within-fire ROC AUC | Severity only | 0.692 | 0.811 | 0.556 |
| Pooled ROC AUC | Gradient boosting | 0.879 | 0.828 | 0.791 |
| Brier score | Gradient boosting | 0.129 | 0.158 | 0.098 |

**Spread across fires and repeats** (gradient boosting):
- Each fire's score, averaged over repeats:
  - forest: median 0.34, range 0.22 to 0.79;
  - shrubland: median 0.41, range 0.11 to 0.82.
- Its mean over each repeat ran from 0.389 to 0.423, and it ranked first in all five.
- It scored 0.467 on training fires and 0.409 on held-out fires. That is the expected direction: a held-out score above the training score would be a warning sign.

The full 10% to 40% budget curve is in `docs/archive/figures_v1/model_recall_curve.png`.

## Comparison with severity alone

Differences in percentage points come from the corrected resampled t-test (Nadeau and Bengio). Its settings: 30 folds, df 29, and a test-to-train cluster ratio of 0.2. Brackets give the 95% interval. Holm's adjustment runs over the four comparisons in each column.

| Comparison | All fires | Forest | Shrubland |
|---|---|---|---|
| Gradient boosting - severity | +11.9 [1.5, 22.4]; p 0.027, Holm 0.053 | +0.8 [-0.5, 2.2]; p 0.23, Holm 0.92 | +23.6 [3.6, 43.5]; p 0.022, Holm 0.045 |
| Logistic - severity | +7.8 [3.4, 12.2]; p 0.001, Holm 0.005 | +0.7 [-1.1, 2.5]; p 0.44, Holm 1.00 | +15.5 [6.9, 24.1]; p 0.001, Holm 0.004 |
| L2 logistic - severity | +7.5 [3.2, 11.9]; p 0.001, Holm 0.005 | +0.8 [-1.0, 2.5]; p 0.37, Holm 1.00 | +14.9 [6.5, 23.3]; p 0.001, Holm 0.004 |
| Gradient boosting - logistic | +4.1 [-3.5, 11.8]; p 0.28, Holm 0.28 | +0.1 [-1.2, 1.4]; p 0.84, Holm 1.00 | +8.1 [-6.8, 23.0]; p 0.27, Holm 0.27 |

**In one sentence:** on fires it never saw, gradient boosting caught 40.9% of each fire's slow-recovery area when treating the 20% of burned area it ranked riskiest, against 28.9% for severity alone. That is 11.9 percentage points more (95% interval 1.5 to 22.4).

What the table shows:

- **The gain is in shrubland.** There, severity alone barely beats a random ranking (0.204 against 0.200). In forest, no model beats severity.
- **Gradient boosting's gain is borderline after adjustment.** Its gain over severity on all fires has a Holm-adjusted p of 0.053. Logistic regression's smaller gain is clearer (Holm 0.005).
- **The two non-severity models can't be told apart.** Gradient boosting minus logistic regression is +4.1, with an interval from -3.5 to 11.8.

## Checks

The first three columns are gradient boosting's gain over severity, in percentage points, mean over the check's folds. The last column is gradient boosting minus logistic regression on all fires. The label checks were run for gradient boosting and severity only.

| Check | All fires | Forest | Shrubland | Boosting - logistic, all fires |
|---|---|---|---|---|
| Main result (30 folds) | +11.9 | +0.8 | +23.6 | +4.1 |
| Without BOBCAT, THOMAS and WALKER (same fits) | +7.8 [-0.9, 16.4] | +0.8 | +17.1 [-0.5, 34.6] | +1.8 |
| Plain random 5-fold on points (one repeat) | +12.2 | +1.0 | +25.6 | +6.7 |
| Train on older fires, test on recent (one split) | +11.9 | +3.8 | +22.1 | -3.1 |
| Leave one region out (4 regions) | +8.5 | +0.2 | +17.8 | +2.3 |
| Equal weight per fire in training | +10.3 | +0.7 | +20.3 | +2.3 |
| Version B, with rain in years 1 and 2 | +12.8 | +0.8 | +25.5 | +5.0 |
| Scored on points with a stable label | +13.1 [3.3, 22.9] | +0.5 | +27.3 | +4.4 |
| Label from the best-J cutoff | +5.1 [-2.5, 12.7] | +0.1 | +9.8 [-4.8, 24.4] | not run |
| Label: below the fire's own threshold at year 3 | -0.4 [-1.2, 0.5] | -0.0 | -0.8 | not run |
| Label from NDVI | -0.0 [-1.5, 1.5] | +0.1 | -0.3 | not run |

- **Random folds on points barely inflate the scores.** The gap against grouped folds is +1.0 points for gradient boosting and -1.6 for logistic regression.
- **Older to recent.** Trained on older fires only, gradient boosting scored below logistic regression on the recent fires (0.363 against 0.394). Its Brier score was much worse (0.225 against 0.143).
- **Leave one region out.** Each region is scored by a model trained on the other three. The comparison column is gradient boosting's score on the same fires in the main 30-fold run:

  | Region held out | Fires | Severity | Logistic | Boosting | Boosting, main 30-fold run |
  |---|---|---|---|---|---|
  | Central | 5 | 0.219 | 0.322 | 0.388 | 0.385 |
  | North | 10 | 0.430 | 0.425 | 0.435 | 0.412 |
  | Sierra | 9 | 0.339 | 0.353 | 0.353 | 0.357 |
  | Southern California | 12 | 0.186 | 0.325 | 0.340 | 0.433 |

  With Southern California held out, its shrubland cutoff was tuned on only 3 clusters (it came out at 0.03), and the north's forest cutoff on 4.
- **Equal weight per fire and adding rain changed nothing measurable.** The changes in gradient boosting's score were -1.6 points [-4.1, 0.9] with equal weights and +0.9 [-3.4, 5.1] with rain.

## Calibration

The calibration fits regress the label on the logit of the held-out risk.

**Pooled over all fires:** intercept 0.081 and slope 0.875.
- Forest: 0.051 and 0.852. Shrubland: 0.143 and 0.821.
- A slope below 1 means the risks are a little too spread out.
- In bins of equal weight, predicted and observed shares stay within about 0.05 of each other.

**Fire by fire**, the calibration is much less even:
- The median slope is 1.03 (interquartile range 0.81 to 1.29).
- The median intercept is -0.10, with an interquartile range from -0.74 to 0.77.
- 11 of the 36 fires have an intercept beyond ±1: 2 forest and 9 shrubland.

Fires where the model's mean risk was furthest from the observed slow share:

| Direction | Fire | Mean predicted risk | Observed slow share |
|---|---|---|---|
| Over-predicted | WILLIAMS | 0.07 | 0.01 |
| Over-predicted | THOMAS | 0.12 | 0.03 |
| Over-predicted | COYOTE | 0.40 | 0.12 |
| Under-predicted | PINE | 0.15 | 0.38 |
| Under-predicted | COUNTY | 0.12 | 0.25 |
| Under-predicted | RANCH | 0.06 | 0.13 |

Use the risks to rank points within a fire, not to compare fires. The figure is `docs/archive/figures_v1/model_calibration.png`.

## What the model relies on

Permutation importance is the drop in the held-out main score when a feature is shuffled. It is the mean over the 30 folds, with 10 shuffles per fold. Point-level features were shuffled within each fire. The two fire-level features were shuffled across the held-out fires, because shuffling within a fire can't change them.

| Feature | Shuffled | All fires | Forest | Shrubland |
|---|---|---|---|---|
| Severity class | within fire | 0.122 | 0.159 | 0.075 |
| Baseline NDVI | within fire | 0.091 | 0.011 | 0.173 |
| Forest or shrubland fire | across fires | 0.040 | 0.017 | 0.068 |
| Elevation | within fire | 0.030 | 0.005 | 0.056 |
| Northness | within fire | 0.004 | 0.001 | 0.008 |
| Slope | within fire | 0.002 | 0.000 | 0.002 |
| Log fire size | across fires | 0.001 | 0.001 | 0.001 |
| Distance to edge | within fire | 0.001 | 0.000 | 0.003 |

- **Severity.** Mean predicted risk rises from 0.08 at severity class 1 to 0.25, 0.46 and 0.57 at classes 2 to 4.
- **Distance to the edge.** The effect is nearly flat: between 0.38 and 0.41 from 70 m to 10 km.
- **In forest**, the model is mostly severity.
- **In shrubland**, it leans on baseline NDVI, elevation and the vegetation group.

Figures: `docs/archive/figures_v1/model_importance.png` and `docs/archive/figures_v1/model_pdp.png`.

**Three fires carry part of the lead.** In BOBCAT, THOMAS and WALKER, all shrubland, slow points sit on low baseline NDVI rather than high severity, and in BOBCAT also at higher elevation.

| Fire | Slow points' severity | Boosting's rank correlation with baseline NDVI | Logistic's rank correlation with severity | Boosting recall | Logistic recall |
|---|---|---|---|---|---|
| BOBCAT | about the same as the rest | -0.78 | 0.50 | 0.82 | 0.60 |
| THOMAS | about the same as the rest | -0.51 | 0.76 | 0.62 | 0.45 |
| WALKER | lower than the rest | -0.77 | 0.85 | 0.59 | 0.04 |

- **Gradient boosting** ranks these fires mostly by baseline NDVI.
- **Logistic regression** ranks them mostly by severity. It applies one severity coefficient to every fire, and in WALKER that points the wrong way.

## Example map

`docs/archive/figures_v1/model_map.png` shows the American River Complex (Government) fire. It is the older forest fire with the median held-out recall among the 9 older forest fires (0.41). The map has 866 points, the observed slow share is 0.47, and the mean predicted risk is 0.43.

## Known limits

**About a quarter of the labels are unstable.** A label counts as unstable when it flips in more than 10% of 199 bootstrap draws that re-estimate the cutoffs:
- Overall that is 6,611 of 27,930 points: 24% of forest and 22% of shrubland, by area weight.
- Instability peaks at shrubland severity class 4 (36.2%) and forest classes 2 and 3 (28.2% and 26.5%).
- Scored on stable points only, the gain over severity holds: +13.1 points [3.3, 22.9].

**The shrubland label is weakly identified.** The J curve is flat, so the one-standard-error rule moved the shrubland cutoff from 0.41 down to 0.10.
- Fold cutoffs ranged from -0.12 to 0.36.
- In the bootstrap, 27 of 199 draws fell below 0.
- Under the best-J cutoff, the area-weighted shrubland slow share doubles (0.125 to 0.257 on held-out points), and the shrubland gain falls to +9.8 points with an interval that crosses zero.

**Recent fires' labels rest on an assumption.** They assume the link between year 3 and year 15, learned in the 2002 to 2010 fires, still holds for the 2017 to 2020 fires under their sensors and climate. Recent fires can't confirm this until they reach year 15. The older-to-recent check tests the model given the labels, not the labels.

**NBR can't tell forest from the shrub that replaces it.** A conifer stand that comes back as shrub can reach RI near 1 and count as not slow. In forest the label measures the return of green vegetation, not the return of forest, so type conversion goes unseen.

**Severity and the label both come from NBR.** MTBS severity is built on the change in NBR, and the RI also uses NBR. Part of the link between severity and "slow" is therefore built in. That makes the severity baseline strong, especially in forest.

**The gain depends on how "slow" is defined.** Under the three alternative labels, gradient boosting's gain over severity can't be told from zero: best-J cutoff, below the fire's own threshold, and NDVI. The own-threshold label marks 92% of forest area slow, which caps recall at a 20% budget near 0.22. That check therefore can't separate the models in forest. The reason the gain disappears under the NDVI label hasn't been examined.

**Three fires carry part of the lead.** Without BOBCAT, THOMAS and WALKER:
- the gain over severity on all fires is +7.8 points [-0.9, 16.4];
- the lead over logistic regression is +1.8.

**No gain in forest.** In forest fires, no model ranks better than severity alone.

**Gradient boosting transferred worse than logistic regression in time.** Trained on older fires and scored on recent ones, it was below logistic regression and less well calibrated.

**Region transfer.** With Southern California held out, gradient boosting scored 0.340 on those fires, against 0.433 in the main run.

**Per-fire calibration varies.** 11 of 36 fires are off by more than 1 on the log-odds scale. Risks are for ranking within a fire.

**Small sample.** 36 fires in 33 clusters give wide intervals. The 20% budget is an assumption; the 10% to 40% curve shows how the comparison changes with it.

**No production fit yet.** Nothing here has been fitted on all 36 fires. The numbers describe the tuning and fitting procedure on held-out fires.

## Files

The `model_*` files below sit in `data/results/`, unless a path is given.

| What | Files |
|---|---|
| Fold assignments and labels | `model_folds.csv`, `model_labels.csv`, `model_cutoffs.csv` |
| Scores | `model_scores_fold.csv`, `model_scores_fire.csv`, `model_scores_model.csv`, `model_scores_checks.csv`, `model_scores_fire_checks.csv` |
| Tests, the model choice and the checks | `model_tests.csv`, `model_selection.csv`, `model_three_fires.csv`, `model_checks.csv`, `model_check_cutoffs.csv`, `model_label_checks.csv` |
| Calibration and explanation | `model_calibration_bins.csv`, `model_calibration_fire.csv`, `model_importance.csv`, `model_pdp.csv` |
| Held-out predictions per point | `model_predictions.csv` |
| Figures | `docs/archive/figures_v1/model_recall_curve.png`, `model_calibration.png`, `model_importance.png`, `model_pdp.png`, `model_map.png` |
| Code | `model/` |

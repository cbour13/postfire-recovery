# Model specification: validation of six models on three feature sets

Written from my written plan for the second round of analysis (kept outside the repository), section 5.6, with decisions D14, D15 and D16 as that plan writes them (listed in `docs/deviations.md`), and committed before any model result on the corrected data or on the new kept sample. Everything that plan adds to the registered model is labelled "added after the first results were seen": the first results are the first-round model run on the archived data. Where that plan leaves a detail open, I take the more conservative reading and mark it **(reading)**, so it can be changed before results are looked at, not after. Section 10 lists what in that plan's model validation no longer fits what has changed since the plan was written.

No citation is added here while the hold on citations stands. Methods are named, and their sources will be cited from the checked reference list.

## 1. Data

- **Warehouse.** The main build as rebuilt under the new NDVI screen rule: 54,087 kept points, 29,648 of them burned.
- **Labeled points.** Kept burned points with an observed year-3 recovery index (NBR) that are not gap-censored in the warehouse outcome, as registered.
- **Censoring weights.** `data/results_v2/ipcw_weights.parquet`, the weights of the rerun on that build. The model reads nothing from the archived results.
- **Outputs.** `data/results_v2/model/`, with a manifest. Nothing is written to `data/results/` or `docs/archive/figures_v1/` (the archived figures, formerly in `docs/figures/`).

## 2. Labels (kept as registered)

- **Slow.** A point is slow when its year-3 recovery index is below a cutoff, one cutoff per vegetation group.
- **The cutoff.** Among older-fire points with a settled year-15 status, the cutoff that best separates "not recovered by year 15" from "recovered" (sensitivity plus specificity minus 1, weighted by area times the censoring weight at the summer that settled the status), searched from -1.00 to 1.20 in steps of 0.01. Then the lowest cutoff whose value is within one standard error of the best, the standard error from 199 cluster-bootstrap draws, seed 42.
- **Per fold.** Thresholds are re-pooled from the training fires, the recovery status is recomputed with them, both censoring models are refitted on the training fires, and the cutoffs are tuned on the training fires' older points. Held-out fires are labeled with the training cutoffs.
- **Other labels, for the checks of section 8.** The best cutoff without the one-standard-error step; below the fire's own threshold for years 1 to 5; the same rule on the NDVI index.
- **Stable points.** The re-pooling bootstrap of the cutoffs, 199 draws, seed 42. A point is unstable when its label differs from the main label in more than 10% of draws.

## 3. Feature sets

Every feature is known within about a year of the fire. No feature uses a summer after the fire, and none uses a held-out fire's data other than the point's own.

**A (registered, always reported).** Severity class as three indicators with class 1 as the reference; elevation; slope; northness, cos(aspect) x sin(slope); distance to the fire's edge; baseline NDVI; natural log of fire acres; forest or shrubland fire.

**B (added) is A plus, per point unless stated:**

1. **Land-cover class.** The NLCD class at the point, from the layer already used for sampling (2001 for older fires, 2016 for recent fires, both before the fire). **(reading)** One indicator per class present among the kept burned points, the most common class as the reference. No class is merged with another.
2. **Pre-fire NBR.** **(reading)** The point's baseline NBR, the geometric mean of the three summers before the fire on corrected NBR, as the warehouse holds it.
3. **Pre-fire NBR slope.** **(reading)** The least-squares slope of summer NBR on year over the valid natural summers among the six before the fire, in NBR per year. Every kept point has at least its three baseline summers.
4. **Heat load.** **(reading)** Entered as eastness, sin(aspect) x sin(slope), beside the northness already in A. Together the two let a model place the warm direction from our own data. The usual heat-load index fixes that direction, or uses a fitted equation, from a published source, and under my rule of section 10 (other people's methods, none of their numbers) no such number is taken. Flat ground gets 0, as northness does.
5. **Distance to the nearest unburned or low-severity pixel.** From the MTBS severity raster of the fire's ignition year. **(reading)** Metres between pixel centres from the point's pixel to the nearest pixel that is class 1 (unburned to low) or class 2 (low), is outside every mapped burn of that year, or is class 5 (increased greenness). The no-data class is skipped. A point whose own pixel qualifies gets 0.
6. **Area of the point's high-severity patch.** From the same raster. **(reading)** The area in hectares of the group of class-4 pixels that contains the point's pixel, pixels joined when they touch by a side or a corner. 0 when the point's pixel is not class 4. No cap on patch size.
7. **Fire-level climate.** Mean annual precipitation and mean temperature at the fire. **(reading)** From the fire-wide gridMET series on disk since the rain model, over water years 1991 through the last water year that ended before the fire's ignition year, so no day on or after ignition enters. The same value for every point in a fire.

The MTBS rasters are downloaded and read locally with no cap, as I decided before this specification was written. Before use, the class at every burned sample point is compared with the class Earth Engine served when the points were sampled. If they differ, or the download is not feasible, features 5 and 6 are not built and that is reported.

**C (added) is B plus, per point:**

8. **Long-run climate.** Annual precipitation and mean temperature from the PRISM normals named in my second-round plan (`OREGONSTATE/PRISM/Norm91m`), the twelve monthly normals summed for precipitation and averaged for temperature. These normals cover 1991 to 2020, which includes years after every fire; the plan names this product knowing that.
9. **Soil available water capacity.** From gNATSGO or POLARIS in the Earth Engine community catalog. **(reading)** Only a layer that the product itself publishes as available water capacity or storage is used. It is not derived by us from other soil layers, because that needs pressure thresholds taken from the literature.

Each dataset ID and band is verified in Earth Engine before use. A dataset that cannot be confirmed is left out and reported. If an extraction stalls on the Earth Engine quota it is not retried indefinitely: what can run on the predictors already on disk is run, and the rest is reported as pending. **(reading)** A feature set that lacks a predictor is run without it, is named as incomplete in every table, and makes the choice of section 7 provisional.

Every predictor is recorded with its source, version and date of access in `data/results_v2/model/predictor_sources.csv`.

## 4. Models

The four registered models, unchanged:

- **Severity only.** Logistic regression on the severity indicators, unpenalized.
- **Logistic.** Logistic regression on the feature set, unpenalized, standardized.
- **L2 logistic.** The same with an L2 penalty, its strength tuned on the registered grid of 11 values from 0.001 to 100.
- **Gradient boosting.** Histogram gradient boosting on the registered grid of 72 settings, no early stopping.

Two added models:

- **Interaction logistic.** Logistic regression with every point-level feature also multiplied by the forest indicator. Fire-level features (log acres, forest, fire-level climate) enter once. **(reading)** Standardized, with an L2 penalty tuned on the registered grid. Its largest value is close to no penalty, so the unpenalized fit is nearly among the candidates, and the penalty keeps the fit finite when a rare land-cover class occurs in one vegetation group only.
- **Constrained gradient boosting.** The registered boosting grid, with predicted risk constrained not to fall as severity rises. **(reading)** Severity enters this model as one ordered feature, class 1 to 4, because the constraint cannot be written on three separate indicators. The trees can still split at every class boundary.

Tuning is inside each fold's training fires, on inner folds grouped by cluster, as registered. Ties go to the simpler setting, as registered. Standardization uses the training points only. Training weights are area times the year-3 censoring weight, rescaled to mean 1.

## 5. Folds (kept as registered)

The 33 inference clusters in 6 folds, repeated 5 times with seeds 42 to 46: 30 folds. Stratified by fire group and vegetation group, clusters whole. The fold assignment is regenerated and must equal the registered one, which is kept as a tracked file, `model/registered_folds.csv`, so the check reads nothing from the archived results.

## 6. Scores

**Primary score (registered).** In each held-out fire, rank the labeled points by predicted risk, take the top 20% of the fire's weight, and record the share of the fire's slow weight caught. The fold score is the mean over held-out fires. Each model is compared with severity only on the 30 fold differences by the corrected resampled t-test, with the registered test-to-train ratio counted in clusters.

**Outcome score (added, decision D14 in `docs/deviations.md`).** In each fold, for the held-out older fires only, the same ranking is scored against actual non-recovery by year 15.

- **Positive.** Not recovered by year 15 under H4's definition: the warehouse's year-15 status, with a point whose recovery interval spans year 15 counted as not recovered and a point censored before year 15 left out and represented through the weights.
- **Weight.** **(reading)** Area times the censoring weight at the summer that settled the point's status, which is how H4 itself weights. My second-round plan says "at year 15"; H4's code uses the settling summer, and the plan says to use H4's definition.
- **Points.** **(reading)** The labeled points of the held-out older fires with a settled status, all severity classes, so both scores rank the same points. The number of settled points left out for lacking a year-3 index is reported.
- **Reported.** Recall at budgets of 10% to 40% in steps of 5 points, and within-fire AUC, beside the primary score, with the same test. If the two scores disagree about which models beat severity or about the choice of section 7, the report says so plainly.

**Budgets.** 20% is the registered budget. Gains over severity at 10% and 30% are reported in one table for both scores.

**Multiple tests.** **(reading)** Holm's adjustment over every model-against-severity comparison on the primary score: five models times three feature sets, 15 comparisons. The same family is adjusted separately for the outcome score.

**Two fixes to the scoring, which I decided on after the first results and describe here before they are applied.** Both are labelled "added after the first results were seen".

1. **Held-out weights.** As registered, held-out fires were scored with censoring weights from a model fitted on all 36 fires, the held-out ones included. Now both censoring models are fitted on the fold's training fires only and applied to the held-out fires. The full model has one effect per fire, shrunk toward zero by its penalty. **(reading)** A held-out fire has no fitted effect and takes zero, the value the penalty shrinks toward. Weights are capped at the 1st and 99th percentiles of the training fires' weights.
2. **Inner-fold cutoffs.** As registered, the labels used to tune a model inside a fold came from a cutoff tuned on all of the fold's training fires, the inner validation fires included. **(reading)** Now, for each inner split, the whole label step of section 2 is redone on the inner training fires only, and the inner validation fires are labeled with that cutoff and weighted by fix 1.

**The registered scoring is kept as comparison rows.** The four registered models on feature set A are also tuned and scored exactly as registered, and reported beside the corrected scoring.

**Differences before rounding.** Every difference between two scores is computed from unrounded fold scores and then rounded for print.

## 7. Choice (kept as registered, extended to the new sets and models)

On the primary score:

1. **Within each model,** the smallest feature set, in the order A, B, C, whose mean is within one corrected standard error of that model's best feature set.
2. **Across models,** each with its chosen feature set, the simplest model within one corrected standard error of the best, in this order: severity only, logistic, L2 logistic, interaction logistic, constrained boosting, boosting.

The standard error is the registered one: the square root of (1/30 plus the test-to-train ratio) times the standard deviation of the best candidate's own 30 fold scores. The paired form is reported beside it. The report says which model the rule picks. No final fit is saved and the model card is not rewritten until I have made the choice.

## 8. Checks held over

- **Logistic regression under the three other labels of section 2, and on stable points.** Each label is refitted in the 30 folds. Stable points are scored from the main fits.
- **Why the gain disappears under the NDVI label.** Recall by model and label; the 2 by 2 table of the NBR and NDVI labels; the within-fire AUC of each single feature against each label. **(reading)** "By model" means all six models on feature set A.
- **Differences before rounding,** as in section 6.
- **Gains at the 10% and 30% budgets,** in one table.

## 9. Tests

Written before the code, with hand-worked answers: each new feature, the two new models' design and constraint, the outcome score, the held-out weights, the inner-fold labels, the two-step choice and Holm's adjustment. The leakage tests are extended to every new feature and to the outcome score: changing everything a held-out fire carries must leave the fold's training side, its tuning and its cutoffs identical.

## 10. What in my second-round plan's model validation no longer fits

- **The kept sample.** That plan assumed the registered sample of 54,078 points. Since the rebuild of section 1 the NDVI inclusion screens read the corrected NDVI and the kept sample is 54,087 points; 3 burned points entered and 2 left. "The label, kept as registered" therefore means the registered rule on a sample that differs by those points. The first-round model outputs describe 27,930 labeled points of the old sample and old values and are not compared point by point.
- **The results folder.** The model code read its censoring weights from `data/results/`, which now holds the archived results, and wrote its tables there and its figures to `docs/figures/` (now `docs/archive/figures_v1/`). It now reads `data/results_v2/` and writes `data/results_v2/model/`.
- **My rule, set before this specification: other people's methods, cited, and none of their numbers.**
  - Heat load, as usually computed, needs a published folding direction or a published fitted equation. Section 3 enters eastness beside northness instead.
  - Soil available water capacity is taken only as a published layer of a data product, never derived by us with literature thresholds.
  - Data products made by others (MTBS, NLCD, gridMET, PRISM, a soil survey) remain inputs and are recorded with source and version. Their class codes are part of their format.
  - The 20% budget, the 10% instability line, the tuning grids and the cutoff search range are this project's own settings, not taken from a paper.
  - The current model card says replanting usually happens 1 to 3 years after a fire and calls severity the rule of thumb managers use. Neither has a source. They are not used in any calculation and are left for the card's rewrite.
- **Checks of the first-round model run that my second-round plan does not list for the model validation.** Random folds on points, older fires to recent fires, leave one region out, equal weight per fire, the version with early rain, calibration, permutation importance and partial dependence. **(reading)** They are not rerun in this validation, and their archived numbers are not carried forward as if they described the new models.
- **The final fit (item 6 of my second-round plan)** waits until I have chosen the model.

## 11. Additions made before any model result

**Added after checking what the data sources offer. No model had been fitted and no score computed.**

- **Where the MTBS rasters come from.** The address the mosaics used to be downloaded from returns "not found", the USGS portal now hands them out only through an interactive bundling service, and the Forest Service image service publishes them resampled to another projection. The rasters are therefore read from Earth Engine's copy of the MTBS annual severity mosaics (`USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1`, image `mtbs_CONUS_<ignition year>`, band `Severity`, its own 30 m grid in EPSG:5070), one window per fire, saved to disk, and features 5 and 6 are computed locally with no cap. This is the copy the sample points' classes came from, so the check of section 3 confirms that the local reading lines up with the sampling; it is not a check against an independent copy. My earlier decision (section 3) asked for a download; this departs from its wording, and the departure is recorded here.
- **Windows.** Each fire's window is its perimeter's bounding box plus 3 km. The build stops if a point's nearest qualifying pixel could lie beyond the window, or if a high-severity patch that holds a sample point touches the window's edge.
- **PRISM.** The collection holds two releases of the 1991 to 2020 monthly normals: images `01` to `12` (dataset version M3) and images `202001` to `202012` (versions M4 and M5, the current release). **(reading)** The current release is used, bands `ppt` and `tmean`.
- **Soil available water capacity is left out.** No gNATSGO asset could be found in the community catalog, and POLARIS there holds hydraulic parameters but no available-water layer. The catalog does hold an available water storage layer from another product (`CSRL_soil_properties/physical/water_storage`). My second-round plan does not name that product, so it is not used without a separate decision. Feature set C is therefore B plus the two PRISM normals, and is named "C without soil" in every table.
- **Held-out weights, a fact behind the reading in section 6.** In the censoring model every row has one years-since-fire indicator and one fire indicator, and only the fire effects are penalized. At the fitted optimum the training fires' effects then average exactly zero. Giving a held-out fire an effect of zero is therefore giving it the average training fire's effect.

**Added while the validation of sections 1 to 9 was fitting. No score had been computed and no saved fit had been opened.**

- **A correction.** The entry above says no gNATSGO asset could be found in the community catalog. That was wrong: I had listed the wrong folder. gNATSGO is there (`projects/sat-io/open-datasets/gNATSGO/raster/aws0_100` and other depth zones; available water storage in mm on a 10 m grid; collections updated in July 2024). Read at the burned sample points, it has no value at 2,872 of the 29,648 kept burned points (9.7%), in 28 fires, including every point of the HONEYDEW fire. The California layer below has no value at 18.
- **My decision, made before any model result: feature set C includes soil water storage from the California Soil Resource Lab layer.** I made it while I still wrongly believed that gNATSGO was missing; the correction and the coverage of both layers are recorded with it.
  - **Asset.** `projects/sat-io/open-datasets/CSRL_soil_properties/physical/water_storage`, band `b1`, listed in the community catalog as "Avail. Water Holding Capacity" under "Soil Properties 800m".
  - **Made by.** The California Soil Resource Lab at UC Davis and UC-ANR, with the USDA Natural Resources Conservation Service. The catalog gives the product's date as Oct 1, 2020; the Earth Engine asset was last updated on July 21, 2021. Neither states a version number.
  - **Resolution.** 800 m cells, on an Albers equal-area grid.
  - **Derived from.** Current USDA-NCSS soil survey data, SSURGO back-filled with STATSGO where SSURGO is not available, aggregated within 800 m cells. The catalog warns that the aggregation "may not match the original data at any given point" and is meant to show regional trends at the statewide scale.
  - **Units.** Not stated in the asset or on the catalog page; the values at the kept burned points run from 0 to 33.
  - **Read as** the value of the cell that holds the point.
- **Points with no soil value (reading).** 18 kept burned points, in CASTLE (12), WITCH (4), COUNTY (1) and HONEYDEW (1). No value is filled in and no point is dropped, so the sample is unchanged: the feature enters as two columns, the value (0 where there is none) and an indicator that there is none. A model can then treat those points as their own group. Both columns are point-level and are interacted in the interaction model.
- **Names.** In every table and in the choice of section 7, "C" is B plus the two PRISM normals plus soil. "C without soil" is a secondary row: it is reported, it is outside the Holm family, and it cannot be chosen.
- **Order.** The soil set is fitted as an extra batch after the running validation, from the same fold packs. The fits already made for C without soil are kept and relabelled.
- **Also confirmed by me before any model result:** the severity rasters from Earth Engine's copy; eastness beside northness; the L2 grid for the interaction model; severity as one ordered feature in the constrained model.
- **Three checks added to the report, defined here before any result.** They use only the saved held-out predictions.
  - **Do a few fires carry the lead?** For each model on its chosen feature set: each fire's primary score averaged over the 5 repeats and its difference from severity only; the mean difference again with each fire left out in turn, reported as its smallest and largest value and the fire behind each; and the model table without BOBCAT, WALKER and THOMAS, the three fires the first-round model run named.
  - **Calibration fire by fire.** For each held-out fire in each repeat, the intercept and slope of a weighted logistic regression of the label on the logit of the predicted risk (a slope of 1 and an intercept of 0 are perfect). Reported per model as the spread across fires, with the pooled reliability table in ten bins.
  - **Older against recent fires, from the same held-out predictions.** The primary score and its difference from severity, averaged over older fires and over recent fires separately. This is a split of the held-out scores. It is not the first-round check that fits on the older fires and scores the recent ones; that needs new fits and was left for a later decision, with an estimate of its run time.

**Added before the soil feature that the models use was built. The validation was still fitting; no score had been computed and no saved fit had been opened.**

- **How the soil layer is read at a point on a line between two cells (reading, marked).** The entry above says the layer is "read as the value of the cell that holds the point". Building it showed that this does not settle every point.
  - **What was found.** All 36,000 burned sample points sit at the centres of 30 m pixels of the severity rasters' grid. The soil layer's 800 m grid uses the same projection parameters, and its lines fall on 10 m steps of that grid. So 888 of the 36,000 burned sample points (719 of the 29,648 kept ones, in all 36 fires) lie exactly on a line between two soil cells, to within 0.0001 m. No single cell holds such a point.
  - **Why it matters.** Earth Engine's point read picks one of the two cells by rounding. Two identical point reads an hour apart returned different cells at 3 points (one each in PINE, APPLE and WALKER), and a lookup done locally from the layer's own grid picked the other cell at 403 of the 888. Away from the lines the three reads agree at every one of the 35,112 points. Where two reads pick different cells at a kept point, the values differ by 1.1 at the median and by up to 13.1; the layer's standard deviation over the kept points is 4.8.
  - **Reading taken.** A point inside a cell takes that cell's value. A point on a line between cells takes the mean of the cells that meet there (two on a line, four at a corner), over those that have a value; it has no value only if none of them has. This favours neither side and does not depend on rounding or on the software. A point counts as on a line when it is within 0.01 m of it; because the points fall on 10 m steps, any tolerance from 0.001 m to 9.9 m picks the same 888 points.
  - **How it is read.** The layer is read from Earth Engine as whole windows on its own grid (no resampling), one per fire, saved in `data/raw/model_predictors/soil/`; the lookup is done locally by a tested function (`model/features.py`, `grid_value_at`).
  - **Other readings that could be chosen instead:** a fixed rule for which side a point on a line belongs to (reproducible, but the side is arbitrary); or Earth Engine's point read as returned (not reproducible at the level of a few points). Changing it means refitting the soil batch only.
  - **A first build is superseded.** The feature was first built from Earth Engine's point read; comparing it with an earlier identical read showed the 3 differing points and led to this entry. No model was fitted on it. The count of points with no value is recounted under the reading above and recorded in `docs/deviations.md`.
- **The three added checks, details fixed before any result.**
  - *Fires carrying the lead:* a count of the fires in which the model is ahead of severity is reported beside the leave-one-fire-out range. The mean over fires is not the headline difference, which averages folds holding unequal numbers of fires; both are shown.
  - *Calibration fire by fire:* each fire's intercept and slope are its medians over the 5 repeats; the spread across fires is given as the smallest value, the quartiles and the largest; the intercept and slope of all held-out predictions pooled are shown beside it. A fire where the fit does not exist (all points slow, none slow, or one risk value) is counted and left out of the spread.
  - *Older against recent, and the table without the three named fires:* differences from severity are tested with the same corrected resampled t-test, over the folds where the score exists for both; these rows are outside the Holm family of section 8.

**Added after the soil feature was rebuilt under the reading above. Still no score computed and no saved fit opened.**

- **Counts under the reading.** Of the 29,648 kept burned points, 28,929 lie inside one soil cell, 716 on a line between two cells and 3 at a corner of four. At the 28,929 the values equal both earlier point reads exactly. **17 points have no value, not 18:** CASTLE 12, WITCH 3, COUNTY 1, HONEYDEW 1. The eighteenth, a WITCH point on a line, has one neighbouring cell with a value and takes it. The entries above that say 18 are superseded by this count.
- **A correction of a time.** The superseded first build was made four minutes earlier than the entry above first said.
- **Code testing.** The soil step, the extra batch and the report's added tables were tried on a copy of the two-fold test run with small grids, in a scratch folder. That run exists to test code; its numbers are not results and are reported nowhere.

## 12. After the validation report: the final fit and five earlier checks

**Written after the validation report was seen and after my choice of model, and committed before the final fit and before any of the five checks was run.** Everything in this section is labelled "added after the first results were seen", like the rest of the model validation.

**My choice.** The logistic regression on feature set A, as the registered rule of section 7 picks. The interaction logistic and constrained boosting on set A are kept as comparison rows.

### 12.1 The final fit

- **What is fitted.** The chosen model on all 36 fires: logistic regression on set A, unpenalized, standardized, on every labeled point, with the training weights of section 4 (area times the year-3 censoring weight, rescaled to mean 1). Standardization uses the unweighted mean and standard deviation of the labeled points of all 36 fires.
- **Labels.** The label step of section 2 on all 36 fires. Checked before writing this: the fold's label step run on all 36 fires gives exactly the cutoffs and the weights of the warehouse's full-data step (`model_cutoffs_full.csv`, `model_labels.csv`), so there is one meaning.
- **What is saved,** in `data/results_v2/model/final_fit/`: the fitted model as a file; the list of its columns and how each is made from a point's raw values (severity class to three indicators with class 1 as the reference, natural log of fire acres, forest indicator); the label cutoffs per vegetation group; a table of the model's numbers (each feature's mean, standard deviation and coefficient, and the intercept) from which a prediction can be computed by hand; a manifest with the commit, package versions and file checksums.
- **No performance number comes from it.** The final fit is not scored on the fires it was fitted on. Every performance number in the report and in the card comes from held-out fires.
- **(reading)** No final fit is saved for the two comparison models. Each would need its tuning redone on all 36 fires, and they are comparison rows.

### 12.2 Five checks of the first-round model run, rerun

For the chosen model and the two comparison models, all on set A, main label. **(reading)** Severity only is fitted and scored beside them in the three split checks, because each of those is read as a difference from severity. The definitions are those of the first-round model run (`model/validate_models.py`, `model/explain.py`, `model/folds.py`, `model/regions.py`), with the readings marked below. I decided not to run the equal-weight and early-rain versions.

1. **Fit on older fires, score on recent fires.** One split: the 18 older fires on the training side, the 18 recent fires held out. **(reading)** It runs through the fold machinery of sections 2 and 6 unchanged: the label step, both censoring models, standardization and tuning use the older fires only; the recent fires are labeled with the older fires' cutoffs and weighted from the older fires' censoring models (the corrected scoring); the inner tuning folds are the registered five folds of the training clusters, each with its own label step. Reported: the primary score over the recent fires, for all, forest and shrubland fires; the difference from severity; the number of fires ahead of severity; and beside each the same fires' mean score over the five repeats of the 30-fold run. One split has no fold-to-fold spread, so no test is made.
2. **Leave one region out.** The four regions as registered in the first round (`model/regions.py`: North 10 fires, Sierra Nevada 9, Central foothills and coast ranges 5, Southern California 12; the table is rebuilt and must show these counts). Each region in turn is held out, through the same machinery as check 1. Reported per region as in check 1, the mean over the four regions, and for each split the cutoffs it tuned with the number of clusters behind each. No test is made.
3. **Random 5-fold on points.** As registered: shuffled five folds of the labeled points, seed 42, ignoring fires; the cutoffs are tuned on the fold's training points only; thresholds, recovery status and censoring weights are the full-data ones, because every fire is on the training side of every fold. **(reading)** Inner tuning folds are plain five folds of the fold's training points, seed 42, as registered for this check, and each inner split tunes its cutoffs on its own training points, the counterpart of fix 2 in section 6. Score: the primary score, each fire scored on its test points, averaged over fires, per fold. Reported: the mean over the five folds beside the mean of the 30 grouped folds, and the gap, random minus grouped. **(reading)** No test is made: the corrected test's ratio is defined for folds of clusters.
4. **Permutation importance.** On the held-out fires of the 30 registered folds, scored by the primary score with the fold's labels and corrected weights. The fitted models of the validation were not saved, so each fold's model is fitted again on the fold's training fires with the setting its saved fit chose. **The refit must reproduce the saved held-out predictions, or the check stops.** As registered: 10 shuffles per fold and feature, seeds (42, repeat, fold); a point-level feature is shuffled within each held-out fire, a fire-level feature (log acres, forest) across the fold's held-out fires; severity is one feature, its three indicators moved together. **(reading)** For constrained boosting the ordered severity is rebuilt from the shuffled indicators, and for the interaction logistic the products with the forest indicator are rebuilt after every shuffle, so each model is given a consistent row. Reported: the mean drop in the score over the 30 folds, for all, forest and shrubland fires.
5. **Partial dependence.** The same refits and held-out points. As registered: severity class 1 to 4, and distance to the fire's edge at 25 values, the weighted quantiles from 2% to 98% of the labeled points. For each value, the weighted mean predicted risk with the feature set to that value for every held-out point of the fold; then the mean over the 30 folds, for all, forest and shrubland fires. For the other features, the direction of the chosen model is read from the final fit's coefficient table.

**Tests,** written before the code with hand-worked answers: the three models' rows rebuilt from set A's columns; the splits by fire group and by region; the random folds' inner splits (inside the fold's training points, never a test point); a single split's scores; the final fit's saved numbers against a prediction computed by hand, and the saved file read back.

**Outputs.** `data/results_v2/model/checks/` and `data/results_v2/model/final_fit/`.

**A note on the record.** The log entry on my decisions after the validation report (`docs/deviations.md`) says these definitions were "committed with this entry". They were committed one commit later (`cd60118`, then this one), still before anything was run.

**A stop in the split checks, found while their inputs were being prepared; no fit of a split check had run and no score of one existed.**

- **What happened.** Fix 2 of section 6 redoes the label step, censoring models included, on each inner split's training fires. In one inner split of two splits the registered censoring model cannot be fitted: an ownership group has point-years but no censoring event among that inner split's training fires, so its unpenalized coefficient runs to minus infinity and the fit does not converge. The cases: fit on older fires, inner split 2 (training fires without SHEEP COMPLEX, WALKER and AMERICAN RIVER COMPLEX: 29,296 point-years on other federal land, no event; all 39 such events among the older fires are in WALKER); Southern California held out, inner split 2 (19,142 point-years on private land, no event). Every outer fit of the five splits converges, and so do the other 23 inner splits. The 30 folds of the validation never met this.
- **What is run, without choosing a way around it.** Severity only and the logistic have one setting each and need no inner split: they are run in every split, so the chosen model's checks are complete. The interaction logistic and constrained boosting are tuned on the inner splits: they are run where all five inner splits exist (the other three regions and the random folds) and **not run** in the two affected splits. Those four cells are reported as not run, and the ways to fill them are left for a later decision. The mean over regions is given over the regions where a model ran, with the count.
- **A check added.** The split inputs are now built by a function that lists a failed inner split instead of stopping; for a split where nothing fails it must equal the validation's fold machinery exactly, or the run stops.
- **The importance and partial-dependence refits** do not depend on this and ran first: 90 refits, each reproducing its saved held-out predictions exactly (largest difference 0). Their tables are written only by the report step.

**My four decisions after the draft model card, recorded before anything below was run.**

1. **The four empty cells stay empty.** The interaction logistic and constrained boosting are not run where an inner tuning split cannot be built (fit on older fires; Southern California held out). The reason is stated in the tables' notes and in the model card.
2. **Final fits for the interaction logistic and constrained boosting on set A are saved too,** so that the external test can report them as comparisons. This replaces the reading of 12.1 that saved none. They are tuned as registered, and if the same censoring problem blocks their tuning on all 36 fires, the work stops there and the problem is reported.
   - **(reading)** The tuning is the validation's own, applied to all 36 fires as the training side: the registered grids (11 penalty strengths; 72 boosting settings), the registered five inner folds of the clusters (seed 42, here over all 33 clusters), the registered inner score, ties to the simpler setting, and fix 2 of section 6 as in every validated fold (each inner split redoes the label step on its training fires and weights its validation fires from those fires' censoring models). This is the reading under which my condition about the censoring model applies. **Before any tuning, the five inner splits are built; if one cannot be built, nothing is tuned or saved and it is reported.**
   - **The other reading,** the "registered tuning" of section 6 (the full-data labels and weights in every inner split, no censoring model refitted): its inner scores are computed beside the first as a diagnostic, and the setting it would choose is reported. If the two readings choose different settings for a model, that is left for a separate decision. No fit is saved under the second reading unless I decide so.
   - The chosen setting is then fitted on every labeled point of all 36 fires with the labels and weights of 12.1, and saved with the model's columns, the rule that rebuilds its row from set A's columns, the cutoffs, the tuning table and, for the interaction logistic, a table of numbers for a prediction by hand. The chosen model's saved fit is not touched. No performance number comes from these fits.
3. **Partial dependence for baseline NDVI** is added to check 5 of 12.2, for the three models, for all, forest and shrubland held-out fires. **(reading)** At 25 values, the weighted quantiles from 2% to 98% of the labeled points' baseline NDVI, built exactly as for distance to the edge. The refits are run again with the same seeds; the importance table and the existing partial-dependence rows must come out unchanged, or the step stops.
4. **In the model card the Southern California lead is never quoted without its caveat** (its shrubland cutoff, tuned on 3 clusters, is -0.15, so the split scores a much rarer label).

**My decision on the tuning of the final fits.**

- **The comparison fits keep the validation's own tuning, as saved.** Nothing is refitted.
- **For the final fits, the "registered tuning" of section 6 is superseded by the validation's tuning.** Section 6 keeps the registered tuning for one purpose only: the comparison rows that tune and score the four registered models exactly as registered, beside the corrected scoring. It is not used for any saved fit.
- **Why: my earlier decision on the leak.** As registered, the labels used to tune a model inside a fold came from a cutoff tuned on all of the fold's training fires, the inner validation fires included, so those fires helped set the cutoff they were then judged by. I had decided to fix this (section 6, fix 2): each inner split redoes the label step on its own training fires. A final fit tuned with the registered tuning would bring that leak back into the choice of its setting. It would also not be the procedure whose held-out scores are reported.
- **What stays as a diagnostic.** The inner scores under the registered tuning remain in the tuning files of the two comparison fits (column `inner_score_registered_tuning`). They choose different settings and are not used.
- **Nothing else changes:** no fit, no table and no score.


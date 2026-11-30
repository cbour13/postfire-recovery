# Specification: five more exploratory checks (second round)

**Written after the results of the recovery analysis, the draft `docs/findings_v2.md` and the first round of follow-up checks (`docs/followup_checks_spec.md`) were seen, and committed before any of these checks was coded, tested or run.** Everything here is exploratory and is labelled "added after the results were seen". There is no pass rule and no adjustment for multiple tests. The registered definitions, hypotheses and verdicts stay as they are, and `docs/findings_v2.md` is not edited.

Where my questions leave a detail open, I take the more conservative reading and mark it **(reading)**, so it can be changed and rerun. Anything beyond those questions is marked **added by me**.

The checks are lettered a to e as in my list of questions. They are a second round: the first round's checks a to e are in `docs/followup_checks_spec.md` and `data/results_v2/followup/`. To keep the two apart, this round's code is `analysis/followup_checks_2.py`, its tests `tests/test_followup_checks_2.py` and its results `data/results_v2/followup2/`.

Data, unless a check says otherwise: the main warehouse (`data/warehouse.duckdb`, the build current when this was written), NBR, the registered thresholds (`int_thresholds_binned`), the registered recovery outcome (`int_recovery`) and the censoring weights saved by the rerun of the recovery analysis (`data/results_v2/ipcw_weights.parquet`). Tests are written first with hand-worked answers.

Words used below, as in the registered rule (`sql/rules/recovery.sql`) and the first round:

- **Observed summer:** a post-fire summer that is valid (at least 3 clear scenes) and natural (before any reburn or management).
- **The bar:** the fire's threshold for the summer's own years-since-fire bin (1 to 5, 6 to 10, 11 to 15, 16 and later).
- **The common bar:** robustness check k's threshold (`analysis/robustness.common_thresholds`): for each bin, the weighted 10th percentile (control weights) of all 36 fires' control-summers, one value for every fire, with no fire-specific part.
- **H4's sample:** kept burned points of the 18 older fires in MTBS classes 3 and 4. **H4's test:** forest's weighted share minus shrubland's, tested by the wild cluster restricted bootstrap (Webb weights, null imposed, 9,999 draws, seed 42, clustered by fire), with the interval by test inversion (`analysis/h4.test_h4`).
- **RI_1:** a point's recovery index in its first post-fire summer, when that summer is observed.

## a. The common bar with the year-15 state

**Question.** The registered H4 uses a first passage and each fire's own bar. The first round moved one of the two at a time: the common bar with the first passage (robustness check k), and the fire's own bar with the state in year 15 (first round, a3). This check moves both.

- **Sample.** H4's sample.
- **(i) Judged on the year-15 summer.** Points with an observed summer in year 15. Outcome 1 if the year-15 index is at or above the common bar for years 11 to 15, else 0. Weights: area weight times the censoring weight at year 15.
- **(ii) Judged on the mean of years 14 to 16.**
  - **(reading)** Only points with all three summers observed are judged. A point missing one of them is left out and represented through the weights; the number left out is reported. Taking the mean of whichever summers exist would mix one-summer and three-summer judgments.
  - **(reading)** Each summer keeps the bar of its own bin, as the registered rule judges every summer: years 14 and 15 take the bar for years 11 to 15, year 16 the bar for 16 and later. Outcome 1 if the mean of the three indexes is at or above the mean of the three bars.
  - **(reading)** Weights: area weight times the censoring weight at year 16, the last of the three summers, because a point must stay in the record through year 16 to be judged.
- **Estimate and test.** H4's test for each of (i) and (ii). Both shares (forest and shrubland) are reported with the difference.
- **Check.** The common bars computed here must equal the saved ones (`robustness_thresholds.csv`, variant `common_threshold`), or the run stops.
- **Added by me, for comparison:** (ii) with each fire's own bars, so that all four combinations of bar and judgment exist. (i) with each fire's own bars is the first round's a3 and is recomputed here as a check against its saved row.
- **Reported beside,** from the saved results: the registered H4, and H4 with the common bar and the first passage (check k).
- **Not changed:** the censoring weights. They describe leaving the record and do not depend on the bar.

**I added this after check a's results were seen, and committed it before it was coded or run.** One more row for check a: the common bar pooled with equal weight per fire.

- **The bar.** For each bin, the weighted 10th percentile of all fires' control-summers in the bin, as for the common bar, but with each fire's control-summers in the bin together carrying the same total weight. In the common bar each control-summer carries its control weight, so a fire with more controls in a bin counts for more (in the bins 1 to 5 and 6 to 10 a fire's total control weight ranges from about 350 to about 4,800).
- **(reading)** Within a fire, the control-summers keep their control weights' relative sizes: each control-summer's weight is divided by its fire's total control weight in the bin. Only the weighting between fires changes, and the controls still resemble the burned points they stand for. **The other reading, reported beside:** every control-summer of a fire equal, weight 1 divided by the number of the fire's control-summers in the bin.
- **Judged on** (i) the year-15 summer and (ii) the mean of years 14 to 16, exactly as in check a, with H4's test.
- **Added by me:** the same bar with the registered first passage (the recovery rule rerun with these bars, as robustness check k does), so that the step from the first passage to the state can be read under this bar too.
- **Reported:** the bars by bin beside the common bar's, and the rows beside check a's. Results in `followup2/a_h4_common_bar_equal_fire_weight.csv`.

## b. Fall-back benchmark on the control points

**Question.** In the first round, a share of recovered burned points later dropped below their bar. How often does land that never burned do the same under the same rule? By construction about one control-summer in ten is below its bar, since the bar is the 10th percentile of the controls' index in the bin (partially pooled).

- **Points.** The kept control points of all 36 fires.
- **Their summers.** The fire's post-fire summers, numbered by the fire's years since fire. Observed means valid and natural, as for burned points; a control leaves its natural record from the summer it burns or is managed. The control's index is the one the warehouse holds (its own three-summer baseline, its fire's control trend).
- **Rule.** `sql/rules/recovery.sql`, unchanged, run on the control points with the registered bars (each fire's own bar by bin). A control "recovers" in the first observed summer at or above its bar whose next observed summer is too.
- **Fall-back measures,** exactly as in the first round's a1 (`fall_back_flags`): among recovered points, the later summers are the observed summers after the confirming summer; (1) at least one later summer below its bar; (2) two later summers in a row below their bars, where "in a row" means successive observed summers.
- **Shares.** By vegetation group and for all fires, among recovered points with a later observed summer (two later in a row for measure 2), and among all recovered points. Burned points beside controls. The burned rows over all severities must equal the first round's saved a1 rows, or the run stops.
- **Weights (reading).** Burned points: area weight, as in a1. Controls: the control weight (`int_control_weights`), the weight the bars were set with, so the controls counted are the ones made to resemble the burned points. The unweighted control shares are reported beside.
- **Rate per later summer.** The weighted number of later summers below their bar divided by the weighted number of later summers (each later summer carries its point's weight). For measure 2: successive pairs of later summers both below, divided by successive pairs. This is the number that compares fairly when follow-up lengths differ.
- **Windows.** All later summers; and, as in a1, later summers in 2013 to 2016 and outside those years.
- **Added by me:** the rate per later summer by the years-since-fire bin of the later summer. Controls recover almost at once, so their later summers sit earlier after the fire than the burned points' do; the bins show whether that changes the comparison.
- **Added by me:** a plain cluster-bootstrap percentile interval (999 draws, seed 42, all 33 clusters; bars, weights and recovery outcomes held fixed) for each rate per later summer and for burned minus control. The shares have no interval, as in a1.
- **Also reported:** the number and share of controls that recover under the rule, the median year of their confirming summer, and the median number of later observed summers, for burned and control points.
- **(reading)** No censoring weight, as in a1.

## c. Share of the drop regained, by vegetation group

- **Measure and rules.** As in the first round's check b: G_3 = (RI_3 - RI_1) / (1 - RI_1), defined (rule 1) for points whose year-1 index is below their fire's bar for years 1 to 5, or (rule 2, the sensitivity row) when 1 - RI_1 is at least 0.10. No trimming.
- **Model.** Stage 1's model with G_3 as the outcome (`analysis/stage1.fit_main`: the severity classes, slope, northness, elevation, distance to the edge, baseline NDVI, one indicator per fire; weights the censoring weight at year 3), fitted separately on the points of forest fires and of shrubland fires, under each rule. Covariates are centred within the group being fitted, as `fit_main` does for whatever sample it is given.
- **Test.** Severity 4 against 1 by the wild cluster restricted bootstrap (Webb, 9,999 draws, seed 42), interval by test inversion; classes 2 and 3 with 999 draws. **(reading)** Clustered by the inference clusters of the group's own fires, since only they are in the fit. Each group has about half of the 33 clusters; the number is reported.
- **Added by me, for comparison:** the same split of the registered outcome, the year-3 index, by group. It is not H1 and does not replace it.
- **Year-15 shares by severity for each group.** The weighted median of G_15 by vegetation group and severity class, older fires, under both rules, with the intervals: these are the year-15 rows of the first round's `b_share_regained.csv`. They are reported from that file and not recomputed.

## d. Are MTBS classes comparable between forest and shrubland?

**Question.** H4 compares forest and shrubland points in MTBS classes 3 and 4. MTBS sets its class limits fire by fire, so a class may mean a different size of drop in the two groups.

**(i) Year-1 index by MTBS class and vegetation group.**

- **Points.** Kept burned points with an observed year-1 summer; reported for the older fires (H4's fires) and for all 36 fires.
- **Weights.** Area weight times the censoring weight at year 1.
- **Reported per class and group:** points, fires, the weighted mean, the weighted 5th, 10th, 25th, 50th, 75th, 90th and 95th percentiles (the project's weighted quantile, `intermediate_models.weighted_quantile`), and the weighted share below the fire's bar for years 1 to 5.

**(ii) H4 on a sample defined by the year-1 index.**

- **Population.** Kept burned points of the older fires with an observed year-1 summer. Points of H4's sample without one cannot be placed and are counted.
- **Size to match (reading).** The number of points in H4's sample, N: every older-fire point in classes 3 and 4, counted without weights.
- **Cutoff (reading).** One cutoff c for both vegetation groups: the N-th smallest year-1 index in the population. The sample is every point with RI_1 at or below c (points tied at c are all in, so the sample can exceed N by the ties). One cutoff for both groups is the purpose of the check: "severely burned" is the same measured drop in forest and in shrubland.
- **The other reading, reported beside:** a cutoff per vegetation group, each chosen to match that group's own number of points in H4's sample.
- **Outcome, weights and test.** Exactly H4's: recovered by year 15 under the registered rule and bars; area weight times the censoring weight at the settling summer; H4's test.
- **Reported:** the cutoff, the points per group and MTBS class in the new sample, how many of them are in H4's sample, the weighted mean RI_1 per group, the two shares, the difference, p and interval, beside the registered H4.

**(iii) H4 with the burned points reweighted so the year-1 index matches between groups.**

- **Sample.** The points that enter the registered H4 test (H4's sample with a settled status) and have an observed year-1 summer. The rest are counted.
- **Method (reading): post-stratification on RI_1.** Ten bins, with edges at the weighted deciles of RI_1 in the two groups pooled (H4's weights). Within each bin, each group's weights are multiplied by one factor so that the bin's share of the group's total weight equals the bin's share in the pooled sample. After that both groups have the same distribution of RI_1 over the ten bins. No model and no functional form.
- **(reading) Common support only.** A bin that holds points of one group only has no counterpart: its points are dropped and counted, and the shares are taken over the remaining bins.
- **Estimate and test.** H4's test with the new weights. **(reading)** The weights are treated as fixed, so the interval leaves out the uncertainty of the reweighting.
- **Ten bins is this project's own setting for this check and comes from no source.** **Added by me:** the same with 5 and with 20 bins, to show whether the answer depends on it.
- **Reported:** the weighted mean and quartiles of RI_1 per group before and after, the effective number of points per group after reweighting (the square of the summed weights over the sum of squared weights), the points dropped, the two shares, the difference, p and interval.

## e. Measurement bounds on the drop at the sensor switch

**Question.** In older shrubland fires the index drops by 0.27 at the 2012 to 2013 switch from Landsat 7 to Landsat 8, beyond a typical year's change (`sensor_switch.csv`, the older-shrubland jump; the value is read from that file). How much of it could a sensor gap explain?

**Conversion used in (i) and (ii).** The index is NBR divided by the point's baseline and by its fire's control trend for the summer (`intermediate_models.recovery_index`). So a gap of g in NBR is g / (baseline x trend) in the index. **(reading)** The trend is included because that is how the index is built; the same numbers with the baseline alone are reported beside.

**(reading, the conservative one for both)** The controls are given no credit. A gap of the same sign in the controls moves the trend the same way and offsets part of the effect on the index. That offset is left out, so each number says what a gap of that size does to the burned points' index on its own.

**Share of the drop.** At the switch, corrected Landsat 7 values are followed by Landsat 8 values. A gap g = corrected Landsat 7 minus Landsat 8 above zero therefore produces a step of -g in NBR. The share of the drop a gap explains is its step on the index scale divided by the drop; a negative share means the gap works against the drop.

**(i) The same-summer Landsat 7 minus 8 gap after correction.**

- **Points.** Kept burned points of the older shrubland fires.
- **Pairs.** The calibration pairs on disk (`data/interim/nbr_calibration_values.csv`, summers 2013 to 2016), under the calibration's own rules (`extract/nbr_calibration.sensor_pairs`: at least 3 clear scenes from each satellite in the same summer, no summer in or after a reburn or management year, none in a year the point burned), in the point's post-fire summers.
- **Gap after correction.** (intercept + slope x Landsat 7) minus Landsat 8, with the applied line (`calibration/nbr_l7_to_l8.csv`). **(reading)** The applied line is used because it is the one in the data. The gap held out by inference cluster (test T1 of the correction's validation, which leaves one inference cluster out at a time) is reported beside.
- **Summaries.** Area-weighted over pairs: the mean gap in NBR, the mean and median gap on the index scale, and the share of the drop it explains. **(reading)** 2013 is the switch summer, so the 2013 pairs are the main row; 2014, 2015, 2016 and the four summers pooled are reported beside.
- **Interval.** Plain cluster bootstrap over the older shrubland fires (999 draws, seed 42), percentile interval, for the mean gap on the index scale and its share of the drop. With 9 fires this interval is rough.
- **Also reported:** the NBR gap that would be needed to explain the whole drop, 0.27 divided by k, where k is the area-weighted mean of 1 / (baseline x trend in 2013) over the older shrubland points observed in both 2012 and 2013 (the points behind the drop); the median of the same; and the mean corrected gap of the same fires' control points in NBR, for context.

**(ii) The MODIS shrubland step.**

- **Steps, in NBR.** From the saved tables, nothing refitted: the step in corrected Landsat minus MODIS for shrubland, with and without the trend term (`nbr_checks/modis_tests_nbr.csv`), and the same without the drought years 2013 to 2016 (`nbr_checks/post_phase2_diagnostics/diag1_without_drought_years.csv`, registered controls; the never-disturbed controls beside).
- **Conversion.** Step x k, with k as in (i), and its share of the drop. The ends of each step's 95% interval are converted the same way.
- **(reading)** The step was measured on unburned ring pixels of the shrubland fires at MODIS resolution. It is applied here to the burned points as a level shift of that size.

**(iii) The NBR line refitted on 2013 to 2018.**

- **Pairs.** The 2013 to 2016 calibration pairs plus the 2017 and 2018 pairs sampled on Nov 12 for the check of Landsat 7 against Landsat 8 in 2017 to 2021 (`data/interim/nbr_checks/l7_l8_2017_2021/`), all 36 fires, burned and control points, under the calibration's rules. No Earth Engine call.
- **Fit.** As the applied line (`extract/nbr_calibration.py`): D = a + b M by least squares with D = Landsat 7 minus 8 and M their mean, every pair weighted equally, one pooled line, CR2 intervals by inference cluster; the map is Landsat 8 = c + d x Landsat 7. Written to `calibration/nbr_l7_to_l8_2013_2018.csv`.
- **This line is not a candidate correction.** It is not put through the validation tests, and the main build does not change.
- **Build.** `run_sql.py` with a new option that names the line file, into `data/warehouse_nbrline-2013-2018.duckdb`; everything else as the main build. The line is applied to summers through 2012, as the main line is. The screens read the original NBR, so the kept sample must equal the main build's (checked, or the run stops).
- **H1 and H4 on that build,** through the path every robustness build takes (`analysis/robustness.run_variant`): thresholds re-estimated, the recovery rule rerun, censoring weights refitted on the build; H1 is stage 1's severity 4 against 1 coefficient and H4 the share difference, each with 9,999 Webb draws and the interval by test inversion.
- **Reported beside:** the registered H1 and H4, and the main build put through the same path, as a check of the path.
- **Also reported:** the refitted line beside the applied line, with the number of pairs per summer.
- **Added by me:** the jump test at the switch (`analysis/sensor_switch.jump_test`, 999 draws) on that build, for older shrubland and older forest, since the drop is what this section is about.

## What is not done

No registered number is recomputed under a new definition and presented as the registered one. `docs/findings_v2.md`, `docs/hypotheses.md`, the model files and `data/archive_v1/` are not touched. `calibration/nbr_l7_to_l8.csv` is not changed. No Earth Engine call is made.

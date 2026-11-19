# Specification: four exploratory checks after Christian's critique of the findings draft

**Written on Nov 18, 2026 at 21:38, after the results of the recovery analysis and the draft `docs/findings_v2.md` were seen, and committed before any of these checks is run.** Everything here is exploratory and is labelled "added after the results were seen". There is no pass rule and no adjustment for multiple tests. The registered definitions, hypotheses and verdicts stay as they are, and `docs/findings_v2.md` is not edited. No citation is added while the hold on citations stands.

Where Christian's request leaves a detail open, the more conservative reading is taken and marked **(reading)**, so it can be changed and rerun.

Data: the main warehouse (`data/warehouse.duckdb`, the build of Nov 17), NBR, the registered thresholds (`int_thresholds_binned`), the registered recovery outcome (`int_recovery`) and the censoring weights of the Nov 17 rerun (`data/results_v2/ipcw_weights.parquet`). Code: `analysis/followup_checks.py`. Results: `data/results_v2/followup/`. Tests are written first with hand-worked answers.

Words used below, all as in the registered rule (`sql/rules/recovery.sql`):

- **Observed summer:** a post-fire summer that is valid (at least 3 clear scenes) and natural (before any reburn or management).
- **The bar:** the fire's threshold for the summer's own years-since-fire bin (1 to 5, 6 to 10, 11 to 15, 16 and later). A summer is "below its bar" when its recovery index is below that threshold.
- **Recovery year:** the first observed summer at or above its bar whose next observed summer is also at or above its bar. **Confirming summer:** that next observed summer.

## a. Falling back

**Question.** The registered rule is a first passage: a later drop does not undo a recovery. How often do recovered points drop below their bar again?

**a1. Later summers below the bar.**

- **Points.** Every kept burned point that is recovered under the registered rule, in all 36 fires.
- **Later summers.** The point's observed summers after its confirming summer. The recovery year and the confirming summer are at or above the bar by definition, so they are not counted.
- **Two measures per point.** (1) At least one later summer below its bar. (2) Two later summers in a row below their bars. **(reading)** "In a row" means two successive observed summers, stepping over gap summers, which is how the registered rule reads "the next summer".
- **Shares.** By vegetation group and severity class, and over all severities, weighted by area weight. **(reading)** The share is taken among the recovered points that have a later observed summer to look at (two later observed summers for measure 2). That gives the larger share. The share among all recovered points is reported beside it, with the counts and the median number of later observed summers.
- **(reading)** No censoring weight is used in a1. The censoring weights describe leaving the record before recovery is settled, not the length of the record after it. Points seen for longer have more chances to fall back, which is why the number of later summers is reported.
- **Windows.** "Overall": every later summer. "2013 to 2016": only later summers whose calendar year is 2013 to 2016, among recovered points that have a later observed summer in those years (two, in a row and both in those years, for measure 2). **Added by me for comparison:** the same for later summers outside 2013 to 2016.
- **Reported.** Shares, counts of points and of fires per cell. No interval and no test.

**a2. State at years 10 and 15.**

- **Points.** Older fires only **(reading)**, so that both years describe the same 18 fires; only they reach year 15. Points with an observed summer in year t.
- **Measure.** The share whose recovery index in year t is at or above its bar, for t = 10 and t = 15, by vegetation group and severity class and over all severities.
- **Weights.** Area weight times the censoring weight at year t, as the recovery curves use. A point without an observed summer in year t is left out and represented through the weights.
- **(reading)** The state is read from the one summer, year t, with no second summer required. This is the plain meaning of "at or above the bar in year t".
- **Interval.** Plain cluster bootstrap over the clusters of the older fires (999 draws, seed 42), percentile interval; thresholds and censoring weights held fixed, so it leaves out their uncertainty.
- **Beside it,** from the saved results: the registered Kaplan-Meier share recovered by year t.

**a3. H4 on the year-15 state.**

- **Sample.** H4's: older fires, severity classes 3 and 4, restricted to points with an observed summer in year 15.
- **Outcome.** 1 if the year-15 recovery index is at or above the fire's bar for years 11 to 15, else 0.
- **Weights.** Area weight times the censoring weight at year 15.
- **Estimate and test.** As H4: forest's weighted share minus shrubland's, tested by the wild cluster restricted bootstrap (Webb weights, null imposed, 9,999 draws, seed 42, clustered by the 18 older fires), with the interval by test inversion (`analysis/h4.test_h4`).
- **Reported beside** the registered H4. It is not H4 and does not replace it.

## b. Share of the drop regained

**Question.** The recovery index at year 3 mixes how far a point fell with how much it has come back. What share of the year-1 shortfall has been regained?

- **Measure.** G_t = (RI_t - RI_1) / (1 - RI_1), where RI_1 is the recovery index in year 1 and RI_t the index in year t, for t = 3 and t = 15. G = 0 means no change since year 1; G = 1 means back to the pre-fire level relative to unburned land.
- **Points.** Kept burned points with observed summers in year 1 and in year t. Year 3: all 36 fires. Year 15: older fires.
- **The rule for points with RI_1 near 1 (reading).** G is defined only for points whose year-1 index is below their fire's bar for years 1 to 5. A point at or above its bar in year 1 is, by the registered definition, within the range of its unburned land: it has no drop to regain, and dividing by a shortfall near zero would make G meaningless. Those points are left out and counted by vegetation group and severity class. The rule uses a registered quantity and no new number.
- **One sensitivity row, added by me.** The same tables under a fixed rule instead: G defined when 1 - RI_1 is at least 0.10. The 0.10 is this project's own setting for this row and comes from no source.
- **No trimming (reading).** G is used as it comes; none was registered. The smallest and largest values and the share of points with G below -1 or above 2 are reported per cell.
- **Medians.** The weighted median of G_t by vegetation group and severity class and over all severities, with weights area weight times the censoring weight at year t, by the project's weighted median, with a plain cluster-bootstrap percentile interval (999 draws, seed 42, censoring weights fixed), as the recovery curves are made.
- **H1 refitted on G_3.** Stage 1's model with G_3 in place of the year-3 index: the same covariates and fire indicators, the same weights (the censoring weight at year 3), on the stage 1 points that have G_3 defined. The severity 4 against 1 coefficient is tested as H1 is (wild cluster restricted bootstrap, Webb weights, 33 clusters, 9,999 draws, seed 42, interval by test inversion); classes 2 and 3 with 999 draws. Reported beside the registered H1. It is not H1 and does not replace it.

## c. Kaplan-Meier share not recovered at years 15 and 20

- **Estimator.** The registered weighted Kaplan-Meier (`analysis/km.py`, `analysis/survival.py`), upper bound, older fires, by vegetation group and severity class and over all severities. The share not recovered at year t is S(t), for t = 15 and t = 20.
- **(reading)** Year 20 is computed as the Kaplan-Meier estimator defines it, on all older fires, each point at risk until its own risk end. Fires whose record ends before year 20 leave the risk set as they end; no fire is dropped by hand. The saved curves stop at year 16 because every older fire is observed that far; beyond it the estimate rests on fewer fires, which is what the counts below are for.
- **At risk, at each of the two years.** The number of points whose risk end is at or after year t and the number of fires they come from, per cell, unweighted; and the same for the points that recover in exactly that year.
- **Interval.** The registered re-pooling cluster bootstrap (999 draws, seed 42): thresholds re-pooled and the recovery rule rerun in every draw, censoring weights held fixed. A draw with nobody at risk at year t in a cell has no value there and is counted.
- **Check.** The year-15 values must equal the saved ones (`km_curves.csv`), or the run stops.

## d. Recent against older forest fires on the six-summer baseline

- **Build.** Robustness check j as it stands (`analysis/robustness.py`): the recovery index rebuilt on the six summers before the fire for burned and control points, thresholds re-estimated, the recovery rule rerun, censoring weights refitted. Nothing in it is changed. **Check:** rebuilt here, it must reproduce the saved row of `robustness.csv` (stage 1's severity-4 coefficient and H4), or the run stops.
- **Model.** The registered discrete-time hazard model for forest fires (`analysis/hazard.py`), main run (upper bound), fitted on that build's point-years. Reported: the hazard ratio of recent against older fires with its interval (CR1 by cluster, t on clusters minus 1), beside the saved main value. The shrubland model is fitted and reported too, since it costs nothing and the two are always shown together.
- **Baseline years.** For each of the 18 recent fires: ignition date, vegetation group, the calendar years of its three baseline summers (-3 to -1) and of its six (-6 to -1), how many of each fall in 2012 or earlier (Landsat 5 and 7, corrected to the Landsat 8 scale) and how many in 2013 to 2016, and the share of its kept burned points with all six summers usable in the six-summer baseline.

## What is not done

No registered number is recomputed under a new definition and presented as the registered one. `docs/findings_v2.md`, `docs/hypotheses.md` and the model files are not touched.

## A note on the record

The header gives 21:38 as the time of writing. That is wrong: I typed it before reading the clock. The file was written and committed at 21:30 (`caf8f48`), before anything was run.

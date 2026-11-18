# Findings: how burned land in California recovers on its own

> **Version 2, draft for approval (Nov 17, 2026).** This file does not replace `docs/findings.md`. The main version is the rerun on sensor-corrected data (`data/results_v2/`, figures in `docs/figures_v2/`). The Nov 8 to 9 results (`data/results/`, called "archived" below) are shown beside it. One part is left for Christian and is marked **[PLACEHOLDER]**: the comparison of the NDVI results with published work. The wording on Martín-Ortiz et al. (2026) was filled in on Nov 17 after the paper was read; it describes the paper's method only. The numbers were updated on Nov 17 after the NDVI inclusion screens moved to the corrected NDVI (see Deviations).

## Bottom line

Severely burned shrubland returns to the normal range of its unburned surroundings within about 6 years (median at the highest severity, interval 6 to 9 years; 7 years across all severities). Severely burned forest regains about 83% of its pre-fire NBR, relative to unburned land, by year 15 (median recovery index 0.83), but mostly stays outside the range of unburned forest: 34% had recovered by year 15, 54% of those whose status at the end of the data is known hadn't by 2026 (a different estimator, finding 3), and forest's median time to recovery across severities is about 15 years (13 to not reached). That pattern is consistent with forest giving way to shrub, which NBR alone can't confirm.

Correcting the older satellites to the Landsat 8 scale changed no conclusion. Every pre-registered verdict is the same, and the largest move in a headline number is the severity effect, from -0.628 to -0.609.

## Data and method

The recovery analysis of the post-fire recovery project. 36 fires in 33 inference clusters: 18 older fires (2002 to 2010, observed 16 to 24 summers after the fire) and 18 recent fires (2017 to 2020, observed 6 to 9), with 29,648 burned sample points and 24,439 unburned control points. The recovery index (RI) compares a point's summer NBR with its own pre-fire level, adjusted by unburned control points 1 to 5 km outside the fire, so RI = 1 means back to the pre-fire level relative to unburned land that year. A point counts as recovered when its RI reaches its fire's control-based threshold, set separately for each years-since-fire bin (1 to 5, 6 to 10, 11 to 15, 16 and later), and stays there for two summers. H1 to H5 were fixed before any result (`docs/hypotheses.md`) and tested with Holm's adjustment; H1 and H4 were rejected, H2, H3 and H5 were not, in both versions. Everything else is exploratory. Intervals are 95%. Numbers without a label are from the corrected version.

What differs between the two versions:

- **NBR.** Summers through 2012, seen by Landsat 5 and 7, are put on the Landsat 8 scale by one line: Landsat 8 = 0.02164 + 0.97795 x stored NBR, fitted on 260,551 same-summer pairs of Landsat 7 and 8 from 2013 to 2016. The archived version used the stored values as they were.
- **NDVI.** Recomputed from every clear scene, with red and near-infrared mapped to the Landsat 8 scale by a line per band before the index is taken. The archived version used the stored NDVI, whose Landsat 5 and 7 bands carried the Earth Engine tutorial's adjustment.
- **Sample.** The registered sample except for 21 points. The NBR rules that decide which points are kept read the original values. Since Nov 17 the two NDVI rules read the corrected NDVI, because the stored NDVI carries the Earth Engine tutorial's band coefficients: 15 points enter the kept sample and 6 leave it, in 4 fires (`calibration/ndvi_screen_changes.csv`). The archived version has the registered sample.
- **Bootstrap block size.** 3,000 m, from the registered rule on the corrected data; the archived run used 2,500 m. Holding 2,500 m gives the same H1 and an H4 of -0.532.
- **Everything else** is the same code, seeds and draw counts. With NBR left uncorrected, the current code gives H1 -0.628 and H4 -0.533, the archived values to three decimals.

The corrections were checked before use and did not pass every check; see Limits.

## Both versions side by side

| Quantity | Corrected (main) | Archived (Nov 8 to 9) |
|---|---|---|
| H1: year-3 RI, severity 4 minus 1 | -0.609 (-0.686 to -0.530), Holm p <= 0.0005 | -0.628 (-0.707 to -0.549), Holm p <= 0.0005 |
| H2: year-3 RI per km from the edge | -0.0001 (-0.015 to 0.013), Holm p = 1 | +0.0003 (-0.014 to 0.013), Holm p = 1 |
| H3: fire effect per 10 points of rain, years 1 and 2 | +0.006 (-0.016 to 0.027), Holm p = 1 | +0.005 (-0.020 to 0.031), Holm p = 1 |
| H4: recovered by year 15, forest minus shrubland | -0.532 (-0.645 to -0.392), Holm p <= 0.0005 | -0.533 (-0.646 to -0.396), Holm p <= 0.0005 |
| H4's shares: forest, shrubland | 37.0%, 90.2% | 36.6%, 89.9% |
| H5: fire effect, recent minus older | -0.004 (-0.107 to 0.098), Holm p = 1 | -0.010 (-0.124 to 0.104), Holm p = 1 |
| Older forest, severity 4: recovered by year 15 | 34.2% (23.9% to 47.4%) | 33.3% (22.9% to 45.8%) |
| Older forest, severity 4: not recovered by 2026 | 53.7% (39.9% to 66.5%) | 54.9% (41.2% to 68.3%) |
| Older forest, all severities: recovered by year 15 | 50.2% (41.7% to 61.4%) | 49.5% (40.6% to 60.6%) |
| Older forest, all severities: not recovered by 2026 | 39.4% (29.0% to 46.6%) | 40.1% (29.3% to 47.5%) |
| Older shrubland, all severities: recovered by year 15 | 90.8% (86.0% to 94.4%) | 90.9% (85.9% to 94.1%) |
| Older shrubland, all severities: not recovered by 2026 | 4.8% (2.2% to 6.8%) | 4.7% (2.5% to 7.0%) |
| Median years to recovery: forest, shrubland | 15 (13 to not reached), 7 (6 to 8) | 16 (13 to not reached), 7 (6 to 8) |
| Median RI at year 15, severity 4: forest, shrubland | 0.83 (0.78 to 0.86), 0.84 (0.76 to 0.94) | 0.82 (0.77 to 0.85), 0.80 (0.73 to 0.90) |
| H4 with one common threshold | -0.163 (-0.301 to -0.013), p = 0.037 | -0.136 (-0.269 to 0.007), p = 0.061 |
| H1 under NDVI | -0.258 (-0.292 to -0.221) | -0.248 (-0.284 to -0.212) |
| H4 under NDVI | -0.263 (-0.407 to -0.111), p = 0.006 | -0.259 (-0.407 to -0.091), p = 0.008 |
| Stage 2 under NDVI: recent minus older | -0.012, p = 0.40 | -0.031, p = 0.041 |
| Stage 2: forest minus shrubland | -0.103 (-0.194 to -0.012), p = 0.027 | -0.094 (-0.192 to 0.004), p = 0.060 |
| Stage 2 weighted by precision: rain per 10 points | +0.016 (0.001 to 0.030), p = 0.034 | +0.018 (0.006 to 0.030), p = 0.007 |
| Forest: recent fires' yearly hazard of recovering against older fires' | 2.38 (1.46 to 3.88) | 2.46 (1.49 to 4.04) |
| Jump in RI at the 2012 to 2013 sensor switch, older forest | -0.019 (SE 0.010), p = 0.040 | -0.003 (SE 0.012), p = 0.84 |
| Jump in RI at the 2012 to 2013 sensor switch, older shrubland | -0.272 (SE 0.091), p = 0.006 | -0.267 (SE 0.100), p = 0.013 |
| Pre-fire drift: RI above the baseline at year -6 | 0.050, joint p = 0.042 | 0.055, joint p = 0.035 |
| If every management-censored point had recovered: H4, forest severity-4 share | -0.435 (Holm p = 0.0008), 47.5% | -0.436 (Holm p = 0.0008), 46.8% |

The full table has 1,477 rows (`data/results_v2/comparison.csv`). The rules for a flag were set before the rerun: a sign change, a p-value crossing 5%, or a move of more than half the archived interval's width. 37 rows are flagged. No Holm verdict changes and none of the 300 time-to-recovery rows is flagged. The flags:

- **H2's sign** (9 rows across files). The distance coefficient is zero to three decimals in both versions.
- **Stage 2's forest term** (2 rows, exploratory). Forest fires' year-3 effect is lower than shrubland fires' by 0.103, and the p-value moved from 0.060 to 0.027; with the pre-fire slope added, from 0.086 to 0.039.
- **The precision-weighted stage 2** (3 rows). Rain's p-value under the check version of the standard error moved from 0.022 to 0.067; the recent term changed sign and is zero in both.
- **H4 with one common threshold** (1 row). From -0.136 (p = 0.061) to -0.163 (p = 0.037); see finding 2.
- **NDVI** (7 rows). Stage 2's recent term, from -0.031 (p = 0.041) to -0.012 (p = 0.40). The joint pre-trend test for older fires moved from p = 0.095 to 0.048 and for severity 1 from 0.040 to 0.145.
- **Shrubland hazard, severity 4 against 1** (4 rows). In years 6 to 10 the p-value moved from 0.041 to 0.054; in years 11 and later the ratio is near 1 in both and changed side.
- **The forest jump at the sensor switch** (1 row). From -0.003 (p = 0.84) to -0.019 (p = 0.040); see Limits.
- **Late-year median RI** (9 rows). Forest medians in years 19 to 21 rose by 0.005 to 0.011 and severity-4 shrubland medians in years 16 to 23 by 0.03 to 0.05, more than half of their narrow archived intervals.
- **One standard-error check of H1** (1 row), which moved with H1 itself.

## 1. High severity lowers year-3 recovery by about 0.61 (H1)

Within the same fire, a point burned at the highest severity (MTBS class 4) has a year-3 RI 0.609 lower than a point at the lowest (class 1), with slope, aspect, elevation, distance to the edge and pre-fire greenness held fixed (interval -0.686 to -0.530; Holm-adjusted p <= 0.0005, since no bootstrap draw out of 9,999 was as extreme and the raw p is a bound). Classes 2 and 3 sit in between (-0.270 and -0.479). For scale, low-severity forest sits near 0.90 at year 3. Archived: -0.628 (-0.707 to -0.549). Chart: `day4_curves_by_severity.png`. Caveat: this is an association, not a cause. Severity follows fuel, weather and terrain, which also shape recovery, and the fire dummies remove only what a whole fire shares.

## 2. Forest stays outside the range of its unburned land far longer than shrubland; much of the gap reflects how steady unburned forest is (H4)

Among moderate- and high-severity points (classes 3 and 4) in older fires, 37.0% of forest had recovered by year 15 against 90.2% of shrubland, weighted for censoring: a gap of -0.532 (-0.645 to -0.392; Holm p <= 0.0005, a bound carried over from H1's). Archived: -0.533. By year 15, severity-4 points in both groups have regained a little over 0.8 of their pre-fire NBR relative to unburned land (median RI: forest 0.83, shrubland 0.84; `day4_curves_by_severity.png`), so the difference is how far that is from normal: within shrubland's year-to-year range, well outside forest's. "Recovered" means indistinguishable from the fire's own unburned land, and forest's unburned land varies less from year to year, so its bar is higher (pooled NBR thresholds about 0.89 to 0.91, against 0.65 to 0.74 in shrubland; `robustness_thresholds.csv`).

With one common threshold per years-since-fire bin for every fire (0.80 to 0.86), the gap shrinks to -0.163 (-0.301 to -0.013; p = 0.037 with 9,999 Webb draws): forest 59.5%, shrubland 75.8%. Against that bar about three tenths of the gap remains, and about seven tenths comes from the different bars. In the archived version the remaining gap was -0.136 and not distinguishable from zero (p = 0.061); this is one of the flagged changes, and it is an exploratory result without adjustment for multiple tests. The split holds for this one common bar only: it is the weighted 10th percentile of all fires' control summers, pooled with the control weights, which favour fires with more controls, and a common bar set another way would split the gap differently. Charts: `day4_km_by_severity.png`, `day4_robustness.png` (right panel). Caveat: neither bar is simply right. The common one sits well above the 10th percentile of shrubland's own unburned land, and NBR can't tell forest turning into shrub from forest growing back. A lasting NBR shortfall of about 17% in forest is consistent with canopy loss, which is the change restoration targets.

## 3. Shrubland recovers in about 7 years; forest takes about 15 (13 to not reached), and 39% hadn't by 2026

In older fires, area-weighted across severity and weighted for censoring, the median time to recovery is 7 years in shrubland (6 to 8) and about 15 years in forest (13 to not reached within the data; archived: 16). Of older-fire forest points whose status at the end of the data is known, 39.4% (29.0% to 46.6%) had still not recovered by 2026, and 53.7% at severity 4 (39.9% to 66.5%), against 4.8% of shrubland (2.2% to 6.8%). These 2026 shares are a different estimator from the Kaplan-Meier share recovered by year 15 (34.2% of severity-4 forest): the Kaplan-Meier share counts every point through its time at risk, while the 2026 share counts only points that recovered or whose natural record runs to 2026, so the two are not complements. Chart: `day4_km_by_severity.png`. Caveat: only the 18 older fires reach year 16, "not recovered" is judged by NBR against the control-based bar (finding 2), and shrubland's long-run position is sensitive to the pre-fire trend (below).

## 4. Distance to the edge, early rain and older vs. recent fires: no effect large enough to detect

Year-3 RI changed by -0.0001 per km from the fire's edge (H2; -0.015 to 0.013). A fire's year-3 effect changed by 0.006 per 10 points of normal rain in years 1 and 2 (H3; -0.016 to 0.027), and recent fires' effects differed from older fires' by -0.004 (H5; -0.107 to 0.098). None was rejected (Holm p = 1 each), as in the archived version. With 36 fires, stage 2 could detect, with 80% power, a rain effect of 0.030 per 10 points and an older vs. recent difference of 0.144; smaller effects fit the data. The pre-registered secondary stage 2, weighting each fire effect by its precision (1 ÷ its squared standard error), found rain +0.016 per 10 points (p = 0.034; archived +0.018, p = 0.007). That disappears in the random-effects version (+0.007, p = 0.37), because the between-fire variance is 97% of the spread (I^2 = 96.6%): weighting by within-fire precision alone ignores how much fires truly differ. Chart: `day4_curves_older_recent.png`. Caveat: these intervals rule out large effects, not small ones, and H5 is confounded with sensor era and climate. The distance is to the fire's outer perimeter, not to the nearest seed source: unburned and low-severity patches inside the fire count too. Year-3 NBR mostly sees shrubs and grass, not seedlings. A distance to the nearest low-severity patch is a next step. Finding 6 looks at rain year by year.

## 5. Management does not explain the forest gap

Points first managed in year 3 or later (507 points, whose record ended by management with years 1 and 2 natural) had year-1 and year-2 RI within 0.014 (SE 0.048, p = 0.80) and 0.014 (SE 0.038, p = 0.76) of never-treated points in the same fires, so that later treatment was not visibly aimed at the worst early damage. The test can't see earlier treatment, such as salvage before year 1. The tipping-point analysis covers every management-censored point in the H4 sample (604), whenever it was treated: no value of the treated land's recovery rate from twice the untreated rate to zero overturns H4 or lifts forest severity-4 recovery by year 15 above one half. Even if every management-censored point had recovered by year 15, H4 would be -0.435 (Holm p = 0.0008) and forest severity-4 recovery 47.5%. On national park and wilderness land, where no one chose what to treat (5 older fires, approximate), 31.8% of severity-4 forest had recovered by year 15 (24.0% to 84.0%) against 86.8% of severity-4 shrubland (81.4% to 91.9%). Archived values differ in the second or third decimal. Chart: `day4_tipping_point.png`. Caveat: FACTS records management only on Forest Service land, so BLM seeding and private work are not seen.

## 6. Rain, year by year (exploratory)

H3 compares fires: did fires with a wetter first two years reach a higher year-3 index? With 36 fires it could only rule out large effects. A second model uses every year instead. It was specified and committed before any of its results (`docs/rain_model_spec.md`), and it is exploratory: no pass rule and no adjustment for multiple tests.

For each burned point and each post-fire year from year 2 on, the outcome is the change in RI since the year before (326,244 point-years at 28,230 points; the average yearly rise is 0.09). It is set against that water year's rain at the fire, as a percent of the 1991 to 2020 normal, with one indicator per fire, per year since fire in each vegetation group and per severity class in each vegetation group, and with the year's temperature anomaly as a control. Weights are area times the censoring weight. Rain is the mean over the gridMET cells that touch the fire's perimeter (8 to 140 cells a fire). Inference is the wild cluster bootstrap by the 33 clusters (9,999 draws); standard errors clustered by cluster and by calendar year together are close to the one-way ones.

| Version | Change in RI per 10 points of normal rain | Interval | p |
|---|---|---|---|
| (a) Main | +0.014 | 0.005 to 0.022 | 0.003 |
| (a) October-to-April rain only | +0.014 | 0.005 to 0.021 | 0.002 |
| (a) Precipitation minus reference evapotranspiration, per standard deviation | +0.048 | 0.010 to 0.088 | 0.013 |
| (b) Calendar-year indicators added | +0.008 | -0.0004 to 0.017 | 0.061 |
| (c) Index without the control adjustment | +0.039 | 0.023 to 0.055 | <= 0.0001 |
| (d) Previous water year added: this year's rain | +0.013 | 0.005 to 0.021 | 0.006 |
| (d) Previous water year added: last year's rain | -0.007 | -0.011 to -0.002 | 0.002 |
| (e) Forest fires only | -0.001 | -0.003 to 0.001 | 0.54 |
| (e) Shrubland fires only | +0.019 | 0.007 to 0.032 | 0.008 |
| (f) Rain at the fire's centre cell | +0.013 | 0.005 to 0.020 | 0.004 |
| (g) Rain by vegetation group, added after the results were seen: shrubland minus forest | +0.013 | 0.007 to 0.019 | 0.0002 |

- **Wetter years go with faster yearly recovery.** The index rises by 0.014 more in a year with 10 more points of normal rain. A year one standard deviation wetter (41 points) goes with 0.057 more index, against an average yearly rise of 0.09.
- **The response is in shrubland.** Fitted separately, shrubland fires give +0.019 and forest fires -0.001, with an interval that rules out anything beyond 0.003 in either direction. Row (g) tests the difference directly, in one fit with a rain by vegetation-group interaction: the shrubland slope is higher than the forest slope by +0.013 (0.007 to 0.019, p = 0.0002). That fit was added after the separate fits had been seen.
- **The controls absorb about two thirds of it.** On the index without the control adjustment the same model gives +0.039, so most of a wet year's effect on burned land is shared with the unburned land around it and removed by the index, as intended.
- **Part of a wet year is given back.** Last year's rain enters with -0.007, about half of this year's +0.013: the index follows the current year's greenness more than lasting growth.
- **It cannot be fully separated from the calendar year.** Wet and dry years are largely statewide: 73% of the variation in rain across fires and years is between calendar years. With an indicator per calendar year the estimate falls to +0.008 and is no longer distinguishable from zero at 5% (p = 0.061). Anything else that differs by year across all fires is mixed into the main estimate.
- **Temperature** is not distinguishable from zero in any version (+0.031 per deg C, p = 0.12 in the main one).
- **It does not contradict H3.** The yearly estimate lies inside H3's interval (-0.016 to 0.027), and H3 could only have detected 0.030 or more.

H3 was also refitted with early rain measured other ways. H3 as registered is unchanged; these rows are robustness checks.

| Rain in years 1 and 2 measured as | Fire's year-3 effect per 10 points | Interval | p |
|---|---|---|---|
| Registered: centre cell, the two water years | +0.0056 | -0.016 to 0.027 | 0.57 |
| Fire-wide weather, the same two water years | +0.0041 | -0.018 to 0.026 | 0.69 |
| From the ignition date through September 30 of summer 2's year | +0.0066 | -0.015 to 0.028 | 0.51 |
| The 24 months from the ignition date | +0.0062 | -0.015 to 0.027 | 0.52 |
| The grid cell that holds the centroid | +0.0051 | -0.017 to 0.027 | 0.61 |

No way of measuring early rain changes H3. The last row exists because of a finding made while building the weather: for five fires the stored centre-cell series is the grid cell next to the centroid's (Limits). Results: `data/results_v2/rain/`. Caveat: the yearly model is an association within fires over time. Where the brief left a detail open, the reading taken is marked in the specification, and each can be changed and rerun.

## What holds up and what doesn't

The robustness table is `data/results_v2/robustness.csv`, one row per check. It holds the stage 1 severity-4 and distance coefficients, the older-fire shares recovered by year 15 and not recovered by 2026, H4, and the stage 2 coefficients wherever stage 1 changes. Rows are exploratory: 999 Webb draws (9,999 for the common threshold), no Holm adjustment. Chart: `day4_robustness.png`. Every row that needs its own warehouse was rebuilt for this version, so no row is carried over from an earlier run. The Kaplan-Meier bands hold the censoring weights fixed in every bootstrap draw, while H4's whole-pipeline interval refits them; the Kaplan-Meier bands therefore leave out the uncertainty in the weights.

- **Early damage is robust.** The Rambachan-Roth bounds keep the year-1 drop in RI (-0.90, all points) significant unless post-fire departures from the pre-fire trend are 20 times the largest pre-fire change (12 in shrubland, 14 in forest); at year 3 the factor is 3.5. HonestDiD treats years -1 and 1 as adjacent, though 27 fires have a burned summer between them, which makes the year-1 smoothness bounds somewhat optimistic. Across every NBR check, H1 stays between -0.584 (Huber, unweighted) and -0.628 (uncorrected NBR; -0.628 without RICO, LA BREA and WALKER), against -0.609 in the main result, and in every rerun no Webb draw out of 999 is as extreme as the estimate (p < 0.001). Under NDVI it is -0.258 (-0.292 to -0.221), on NDVI's compressed scale.
- **Long-run shrubland recovery is sensitive to the pre-fire trend.** Burned points were already drifting before the fire: RI was 0.050 above the baseline at year -6 (joint pre-trend test p = 0.042). In older shrubland fires, the year-10 shortfall (-0.148; -0.273 to -0.024) stops being distinguishable from 0 if post-fire trend violations reach about 4% of the largest pre-fire change (breakdowns are resolved to 0.01). In older forest fires the shortfall survives violations up to 1.38 times that change (archived: 1.09). Rebuilding the index on six pre-fire summers instead of three moves H1 to -0.603 and H4 to -0.519.
- **What moves H1 or H4, and by how much.** H4 stays between -0.507 (without RICO, LA BREA and WALKER) and -0.567 (own baseline, no control adjustment) under every check that keeps NBR and the fire-specific threshold. Controls only 2 to 5 km out give -0.535; dropping reburned points -0.531; dropping points with an earlier fire 10 to 15 years before -0.540; NBR screens of 0.05 and 0.15 give -0.547 and -0.513; censoring disturbance flags -0.531; one threshold per fire -0.543; vegetation-blind thresholds -0.518. Two checks change the definition of recovery and move H4 a lot: one common threshold (-0.163, finding 2) and NDVI (-0.263; -0.407 to -0.111; p = 0.006).
- **The sensor correction and the sample rules.** Leaving NBR uncorrected gives H1 -0.628 and H4 -0.533, the archived values. Correcting forest fires only, with shrubland fires on original values, gives -0.618 and -0.530. Applying the inclusion cutoffs on the corrected scale to every fire gives -0.596 and -0.534; applying the registered cutoffs to corrected values, which lets in 1,027 points with unstable indexes, gives -0.617 and -0.546. Leaving near-zero control summers (original NBR at or below 0.03, or 0.05) out of the control-trend fit gives H1 -0.598 and -0.593 and H4 -0.54 both times.
- **NDVI agrees in forest and disagrees in shrubland.** NDVI's index sits much closer to 1: in forest the median year-1 RI is 0.63 against NBR's 0.19, and 0.94 against 0.89 at year 15 (`day4_ri_both_indices.png`). Forest shares recovered by year 15 nearly match (all severities 51.5% NDVI vs. 50.2% NBR; severity 4, 37.2% vs. 34.2%). Shrubland is much lower under NDVI (69.9% vs. 90.8%; severity 4, 63.5% vs. 91.3%). That halves H4 (`day4_curves_by_severity_ndvi.png`). The archived version's one exploratory NDVI signal, a lower year-3 effect in recent fires (-0.031, p = 0.041), is not there on corrected NDVI (-0.012, p = 0.40); on stored NDVI the current code reproduces it. Two rows bracket the NDVI correction: on stored NDVI, H1 is -0.248 and H4 -0.260 (p = 0.008); without the 1,169 kept points whose corrected NDVI moved by more than 0.10 in a summer that decides their baseline or status, -0.257 and -0.254 (p = 0.007). **[PLACEHOLDER: comparison of these NDVI results with published work. Christian writes this.]**
- **Recent forest fires recover faster per year, which may be sensor era or climate.** In the forest hazard model, recent fires' yearly hazard of recovering is 2.38 times older fires' (1.46 to 3.88). A Landsat 8/9-era term lowers that to 2.01 (1.13 to 3.56), with the era itself at 1.33 (0.83 to 2.11). In shrubland the era term is 1.85 (0.97 to 3.53; p = 0.059). Era and climate are both differences in calendar time, so neither can be told apart from the older vs. recent comparison.
- **The drop in shrubland RI at the 2012 to 2013 sensor switch is not a sensor artifact.** Older shrubland RI drops by 0.27 there beyond a typical year's change (SE 0.09, p = 0.006), about two thirds of its typical yearly variation. The archived version could not separate the sensor from California's 2012 to 2016 drought. The correction leaves the drop unchanged (-0.272 against -0.267), so the sensor is not what causes it. In the burned-point index the drop can only understate shrubland recovery after 2013, so it works against H4, not for it. Forest RI now shows a small jump (-0.019, SE 0.010, p = 0.040; archived -0.003, p = 0.84), about a fifth of forest's typical yearly variation.
- **Other checks.** Points that later reburned differed from never-reburned points in the same fires by 0.044 in year-1 RI (SE 0.035, p = 0.23) and -0.021 in year 2 (SE 0.030, p = 0.51). Disturbance flags censored 1,518 burned points and removed the later summers of 1,706 controls (13,571 control summers) from the thresholds (`robustness_disturbance_flags.csv`). With controls only 2 to 5 km out, 5 fires needed their balance target moved to keep 100 effective controls.
- **LandTrendr cross-check.** On 3 older fires drawn at random in advance (SHEEP COMPLEX and LIME COMPLEX, forest; WILLIAMS, shrubland), LandTrendr was rerun on the corrected NBR series. Its recovery year (the first year its fitted NBR reaches 80% of the pre-fire value) ranks points much as ours does: Spearman 0.70, 0.68 and 0.59 among points recovered under both. The two agree on "recovered by year 15" for 80%, 72% and 90% of points. LandTrendr's year is 1 year later than ours at the median in SHEEP COMPLEX, and 4 and 2 years earlier in LIME COMPLEX and WILLIAMS. Most of that gap is low-severity forest: of the 157 LIME COMPLEX points LandTrendr calls recovered in year 1 and we call recovered later, 93% are severity 1 or 2 (`landtrendr_year1_subset.csv`), because 80% of pre-fire NBR is a lower bar than forest's control-based threshold (about 0.9). Removing LandTrendr's cap on recovery speed (recoveryThreshold 1) leaves WILLIAMS unchanged (Spearman 0.58, agreement 91%). The saved LandTrendr run on uncorrected inputs, set against the corrected index, gives Spearman 0.72, 0.67 and 0.60 and agreement 82%, 70% and 91% (`landtrendr_agreement_rawinput.csv`); the archived version, uncorrected on both sides, 0.70, 0.66 and 0.60 and 83%, 70% and 91%. Chart: `day4_landtrendr.png`.

## Comparison with published work

**[PLACEHOLDER: comparison of the NDVI results with published work. Christian writes this section.]**

**Our recovery rule and Martín-Ortiz et al. (2026).** `docs/plan.md` says our rule "follows" this paper: "an empirical threshold from each fire's own unburned controls, and recovery counted only once it persists". The paper was read in full on Nov 17. That description holds only in part. What follows is the paper's method, in our words. None of its numbers or results is used anywhere in this project.

What the paper does:

- **Baseline.** It compares burned land with three baselines, one at a time. The first is the burned land's own NDVI in the years before the fire, summarized as a typical year. The second is unburned control land in a narrow strip beside the fire perimeter, compared date by date. The third is the same control land summarized as a typical year over the whole record. Burned and control land are the two sides of one pre-fire vegetation patch, drawn by image segmentation and cut by the perimeter. A second sample, drawn at random without patches, is analyzed beside it.
- **Threshold.** A tolerance on the percent difference between burned and baseline NDVI. It is one value, set from the paper's own data: the range that held nearly all the periods in which a statistical test found no difference between burned and baseline pixels.
- **Persistence.** Recovery must persist. The recovery year is the first year in which burned NDVI, relative to the baseline, stays above the threshold through an unbroken run of months. The series has one value per satellite revisit all year round, with gaps filled and the series smoothed.
- **Not stated in the paper.** What happens if land meets the rule and later falls back below the threshold. How land that never meets the rule enters the summary of recovery times. The threshold also appears in two forms that do not agree exactly, a two-sided band and a lower bound; the recovery-year rule is written with the lower bound.

How our rule differs:

- **Baseline.** We use one baseline that combines the paper's first two: each point's own level in the 3 summers before the fire, adjusted by how the fire's unburned controls changed in the same summer. Our controls lie 1 to 5 km outside the perimeter and are weighted to resemble the burned points. They are not the other half of the same patch.
- **Threshold.** Ours is a level of the recovery index, not a percent tolerance: the weighted 10th percentile of the same index among each fire's unburned controls, by years since fire, partially pooled. The paper has no percentile of control values and no threshold per fire, so this part of our rule does not come from it.
- **Persistence.** We require a summer at or above the threshold with the next observed summer also at or above it. We use one median per summer and interpolate nothing.
- **Unit and censoring.** The paper sets one recovery year per patch, from the median of sampled pixels. We set it per point, and a point not yet recovered when its record ends is treated as censored.
- **Index.** The paper uses NDVI, beside a classifier's probability that a pixel is the pre-fire pine. We use NBR, with NDVI as a check.

What we took from the paper is the approach: an empirical threshold in place of an exact return to the baseline, the requirement that recovery persist, and the comparison of baseline definitions. Our version of that comparison is the check that reruns H4 on each point's own pre-fire baseline without the control adjustment (-0.567 against -0.532).

Reference: Martín-Ortiz, P., Iranzo, C., Borini Alves, D., Montorio, R., and Pérez-Cabello, F. (2026). Effect of baseline definition on post-fire resilience metrics derived from Landsat time series in *Pinus halepensis*. *Remote Sensing* 18(9), 1352. https://doi.org/10.3390/rs18091352

No other comparison with published recovery results is drafted, because the papers it would rest on were not read in this run. The papers that were read are method sources, and what was taken from each is recorded in `docs/deviations.md`: Martín-Ortiz et al. (2026) for the recovery rule, as described above, Chen et al. (2024) for calibrating each band between satellites, Roy et al. (2016) for the BRDF normalization that was tested and not adopted, the HLS v2.0 user guide for the normalization target, and FAO Irrigation and Drainage Paper 56 for reference evapotranspiration (finding 6).

## Limits

**The sensor corrections did not pass every check.** Every number below is reported against the tolerance set in advance (0.005 for a vegetation group's mean gap, 0.01 for a fifth of level, 0.01 for the MODIS step). Christian's statement of Nov 16: that 0.005 tolerance was set stricter than published practice, in error; it was based on a quarter of year-to-year noise, not on a published standard, and no such standard exists. Nothing is re-scored.

- **NBR line.** It passes the held-out checks by cluster and by year, by years since fire, by fifths of level, on freshly burned land and for Landsat 8 against 9. It fails in other years in 2019 (+0.0067 forest, +0.0053 shrubland; 2017 and 2018 are within 0.005), and the gap grows as Landsat 7's orbit drifts (+0.014 to +0.038 in 2020 and 2021, years the analysis does not take from Landsat 7). Against MODIS, an independent sensor, it passes for forest (step 0.000), fails for shrubland (-0.018, interval -0.035 to -0.000) and is inconclusive for all fires (-0.009). Without the drought years 2013 to 2016, or with rain in the model, the shrubland step is about -0.008 and inconclusive.
- **A band-level alternative was not better.** Four versions of per-band calibration after Chen et al. (2024) were fitted and tested under rules set before the fits. None qualified: each missed freshly burned forest (-0.011 to -0.016) and the lowest fifth of freshly burned land (-0.013 to -0.014), and left the MODIS shrubland step at -0.020 to -0.021. NBR therefore stays on the one line.
- **NDVI is an override.** The pre-set rule selected no NDVI correction. Christian adopted the pooled band lines without BRDF normalization knowing that they fail the 0.005 tolerance in seven cells:

| Link | Cell | Gap |
|---|---|---|
| Landsat 5 to 7 | forest, leave one cluster out | +0.0061 |
| Landsat 5 to 7 | forest, leave one year out | +0.0058 |
| Landsat 5 to 7 | burned forest, years 1 to 3 after fire | +0.0179 (uncorrected gap -0.0163) |
| Landsat 7 to 8 | shrubland, leave one cluster out | -0.0067 |
| Landsat 7 to 8 | shrubland, leave one year out | -0.0065 |
| Landsat 7 to 8 | burned shrubland, 4 to 10 years after fire | -0.0088 |
| Landsat 7 to 8 | burned shrubland, 11 years and over | -0.0066 |

- **NDVI against MODIS.** With the trend term the corrected NDVI fails for all fires (-0.017), forest (-0.012) and shrubland (-0.022); the stored NDVI it replaces failed by more for all fires (+0.029) and forest (+0.046) and was inconclusive for shrubland (+0.012). In other years (2017, 2018, 2019) the mapped Landsat 7 NDVI sits +0.005, +0.001 and +0.006 from Landsat 8 in forest and -0.007, -0.008 and -0.002 in shrubland. Without the trend term the corrected NDVI passes for shrubland and is inconclusive otherwise.
- **How far NDVI moved.** At kept points, summers through 2012, corrected minus stored NDVI is +0.042 at the median (+0.056 in forest, +0.022 in shrubland). 2.1% of point-summers move by more than 0.10, mostly in forest, in summers seen by Landsat 5 only, in the HONEYDEW fire and at very dark pixels. 1,169 kept points have such a move in a summer that decides their baseline or status; the NDVI results without them are in the robustness table.
- **Clipping.** At very dark pixels the mapped red can turn negative and push a scene's NDVI above 1. Corrected NDVI is clipped to -1 to 1. That changes five point-summers at three deep-shadow burned points of the HONEYDEW fire and no other value.

**Limits of the design.**

- **Association, not cause.** Severity, vegetation type and fire era are not assigned at random. H5 compares fires that differ in calendar time, sensor and size at once: the older forest fires are 9,614 to 27,234 acres and the recent ones 22,300 to 381,441.
- **The 36 fires were chosen by hand** from shortlists that met written screens, not drawn at random. The external test fires planned for a later phase are the check on that.
- **NBR is not forest.** The index can't tell forest regrowth from shrub taking its place, and year-3 NBR mostly sees shrubs and grass.
- **Near-zero baselines.** The kept sample holds points whose pre-fire NBR is close to zero, where a ratio index is unstable: a baseline summer below 0.03 at 235 older and 71 recent burned points and at 168 older and 69 recent controls. In older shrubland fires, near-zero control summers also carry weight in the control trend; the two rows that leave them out are in the robustness list above.
- **Controls.** Three fires reach the floor of 100 effective controls only by stopping short of exact balance: KNIGHT at 83% of the way (largest remaining difference 0.27 standard deviations), MILLARD at 88% (0.11) and BULL at 99% (0.01). Control points are dropped from the summer they burn, and land that burned within 10 years before the fire was never sampled, but older burns are not excluded. Controls are flagged for disturbance and the flags are applied only in one robustness row.
- **Management records** cover Forest Service land only.
- **Pre-fire drift.** Burned points were drifting upward before the fire (0.050 at year -6), which limits what can be said about shrubland beyond year 10.
- **Only the 18 older fires reach year 16**, nine per vegetation group, so every long-run number rests on nine fires.
- **Weather.** The registered rain measure is read at one grid cell at each fire's centre and counts whole water years, so a June fire's first three months are not counted and a December fire's first year includes two months before ignition. Finding 6 reports both alternatives. For five fires (THOMAS, ALAMO, EL DORADO, POWER, COYOTE) that one cell is the cell next to the one that holds the centroid, about 4 km to the north or east; at the centroid's own cell their registered rain would differ by -5.8 to +5.0 points of normal, and H3 would be +0.0051 instead of +0.0056. gridMET marks September 12 to 30, 2026 as provisional, and it has revised the temperatures of September 30 since the centre-cell series was downloaded on Nov 8; the stored series is kept.

## Deviations from the pre-registration

The dated log is `docs/deviations.md`. In short:

- **The main version is the corrected one.** The pre-registration did not foresee a sensor correction. The corrected results are the main version and the archived results are reported beside them, as decided in plan brief v13.
- **The NDVI correction is an override of a pre-set rule,** and the tolerance behind that rule was later stated to be stricter than intended (Limits).
- **The NDVI inclusion screens read the corrected NDVI,** decided on Nov 17 before any result under the new rule existed. The registered screens read the stored NDVI, which carries the Earth Engine tutorial's band coefficients. The kept sample now differs from the registered one by 21 points. Against the results under the registered screens, kept in `data/results_v2_registered_screens_2026-11-17/`, one of 1,505 rows is flagged, a sign change of a coefficient at zero, and no verdict changes.
- **Rows added after results were seen,** each labelled as such in the log: the forest-only correction, the two control-trend cutoffs, the NDVI row without 1,169 points, the four MODIS diagnostics, and the rain model of finding 6 with H3's extra rows, whose specification, including its dated additions, was committed before any of its results.
- **H4's direction was visible before registration.** As `docs/hypotheses.md` says, Day 3 summaries already showed it: among moderate- and high-severity points in older fires, area-weighted and not weighted for censoring, 30.2% of forest and 88.3% of shrubland points had recovered by year 15 (NBR).
- **Hand-coded wild bootstrap.** `docs/hypotheses.md` names the wildboottest package for H1 and H2. Its version 0.3.2 ignores regression weights, and stage 1 and H4 are weighted, so the wild cluster restricted bootstrap is coded by hand (`analysis/wild_bootstrap.py`), checked against wildboottest on unweighted data and against brute-force weighted refits.
- **The 10/8 recent split.** The plan expected 9 fires in each vegetation x fire-group cell. The older fires are 9 forest and 9 shrubland, but the recent fires are 10 forest (8 clusters) and 8 shrubland; the labels were used as they are.
- **H4's wording.** The plan's "high-severity" became "moderate- and high-severity (MTBS classes 3 and 4)", the same sample, written into `docs/hypotheses.md` before any recovery-analysis result.
- **Random-effects stage 2.** The pre-registered secondary version weights fires by 1/SE^2. After seeing it, a random-effects version weighted by 1/(SE^2 + between-fire variance) was added, because the between-fire variance is 97% of the spread; it is reported alongside, and the unweighted confirmatory result is unchanged.
- **LandTrendr fires stratified by vegetation.** The plan said 2 or 3 fires chosen at random in advance. They were drawn within vegetation groups, 2 forest and 1 shrubland (seed 42), and recorded in `data/results/landtrendr_fires.txt` before computing, because forest is where NBR's measure is most in doubt.

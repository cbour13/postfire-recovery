# Rain model specification (exploratory)

Written from my written plan for the second round of analysis (kept outside the repository), section 5.5, and committed before any result of this model was computed. H3 stays as registered; everything here is exploratory, with no pass rule and no Holm adjustment. Where that plan's wording left a detail open, the reading I took is stated and marked **(reading)**, so it can be changed before results are looked at, not after.

## 1. Weather

- Source: gridMET (`IDAHO_EPSCOR/GRIDMET` in Earth Engine), daily precipitation `pr` (mm) and minimum and maximum temperature `tmmn`, `tmmx` (kelvin, converted to deg C), 1990-10-01 to 2026-09-30.
- **Fire-wide series.** For each fire, the gridMET cells that intersect its perimeter (the perimeter polygon in `data/interim/sampling_areas.gpkg`; a cell counts when its square shares area with the polygon). Each day's value is the unweighted mean over those cells.
- **Centre-cell series.** The first-round extraction's series at each fire's centroid cell, kept for comparison (`stg_weather_daily`).
- Daily mean temperature is (minimum + maximum) / 2, as in `stg_weather_daily`.

## 2. Measures, per fire and water year

A water year runs October 1 to September 30 and is named by the year it ends. Normals use water years 1991 to 2020, as registered.

1. **Percent of normal (primary).** 100 x water-year precipitation / its 1991 to 2020 mean. The regressor is per 10 points.
2. **October to April percent of normal.** 100 x precipitation from October 1 to April 30 of the water year / the 1991 to 2020 mean of the same months. Per 10 points.
3. **Precipitation minus reference evapotranspiration.** The water year's total precipitation minus its total Hargreaves reference evapotranspiration, standardized within fire: (value - mean over 1991 to 2020) / standard deviation over 1991 to 2020 (n - 1 in the denominator). Per standard deviation.
   - Hargreaves, as FAO Irrigation and Drainage Paper 56 (Allen et al. 1998) prints it, Equation 52: ETo = 0.0023 (Tmean + 17.8) (Tmax - Tmin)^0.5 Ra, with ETo and Ra in mm/day. A day with Tmax below Tmin contributes 0.
   - Ra, extraterrestrial radiation, from latitude and day of year by the same paper's Equations 21 and 23 to 25 (Gsc = 0.0820 MJ m-2 min-1; dr = 1 + 0.033 cos(2 pi J / 365); delta = 0.409 sin(2 pi J / 365 - 1.39); omega_s = arccos(-tan(phi) tan(delta))), converted to mm/day by 0.408 (Equation 20).
   - **(reading)** Evapotranspiration is computed per cell from the cell's own temperatures and latitude and then averaged over the fire's cells, like the other variables; the centre-cell version uses that cell.
- **Temperature anomaly.** The water year's mean daily mean temperature minus its 1991 to 2020 mean, in deg C.

## 3. Model

- **Sample.** Kept burned points. Point-years for post-fire years t of 2 and later in which the point is natural in years t and t - 1 and both summers are valid (at least 3 clear scenes), so both have a recovery index.
- **Outcome.** The change in the NBR recovery index from t - 1 to t (the control-adjusted index of the main warehouse).
- **Regressor.** The measure for the water year ending in summer t.
- **Fixed effects.** Fire; years since fire by vegetation group (one indicator per year since fire in each group); severity class by vegetation group. Reference levels (year 2, severity 1) are dropped within each group, and any further indicator that is an exact combination of the others is dropped; the rain coefficient does not depend on which.
- **Control.** That water year's temperature anomaly.
- **Weights.** Area weight x the censoring weight at t (`ipcw_weights.parquet` from the full rerun of the recovery analysis).
- **Inference.** Wild cluster restricted bootstrap by inference cluster (33 clusters), Webb weights, null imposed, 9,999 draws, seed 42 (`analysis/wild_bootstrap.py`); 95% interval by test inversion. Also reported: the standard error clustered two ways, by inference cluster and by calendar year: the sum of the two one-way clustered variance matrices minus the one clustered on their intersection, each with its own small-sample factor G / (G - 1) x (N - 1) / (N - K).

## 4. Versions, all reported

- (a) Main: as above. Also run with measures 2 and 3 in place of measure 1.
- (b) Conservative: (a) plus calendar-year indicators. Calendar year equals ignition year plus years since fire, so one further indicator is redundant and is dropped.
- (c) (a) on the index without the control adjustment: the outcome is the change in NBR(t) / the point's baseline NBR, to show how much of rain's effect the controls absorb.
- (d) (a) with the previous water year's measure added (the water year ending in summer t - 1); both coefficients are reported.
- (e) (a) by vegetation group **(reading)**: fitted separately on forest fires and on shrubland fires.
- (f) (a) with centre-cell weather for the measure and the temperature anomaly.
- (g) **I added this version after the results of versions (a) to (f) and of the H3 rows had been seen**, and wrote it here before it was run. Version (a), primary measure, with a rain by vegetation-group interaction, to test the forest and shrubland difference directly.
  - One fit on all point-years. The measure enters once, and once more multiplied by an indicator for shrubland fires. The first coefficient is the forest slope; the second is the shrubland slope minus the forest slope, and its test is the test of the difference.
  - Everything else is as in (a): the same sample, outcome, fixed effects, weights and inference, and one temperature-anomaly coefficient common to both groups. Because that coefficient is shared, the two slopes need not equal the separate fits of (e) exactly.
  - Reported: the difference, and each group's slope from the same fit (the same model written with one rain column per group, so each slope has its own bootstrap test and interval).
  - Unlike (a) to (f), this version was specified knowing what (e) gave for each group. It is labelled "added after the results were seen" wherever it is reported.

## 5. Two robustness rows for H3

H3's registered test is stage 2 (`analysis/stage2.py`): fire effects on rain in the first two years after the fire (the mean percent of normal over the water years ending with summers 1 and 2, centre cell), a forest indicator and a recent indicator, unweighted, CR2 with Bell-McCaffrey degrees of freedom. The rows refit that same model with the rain column replaced:

1. **Fire-wide weather.** The same two water years, from the fire-wide series.
2. **Rain counted from the ignition date** **(reading)**. Centre cell, as registered. Total precipitation from the ignition date through September 30 of summer 2's year, as a percent of normal for that same window: the mean of the totals over the same window shifted back by whole years, for every shift whose end date falls on September 30 of 1991 to 2020 (February 29 moves to February 28).
   - A second reading is reported beside it, labelled as such: the 24 months starting on the ignition date, normalized the same way with end dates in 1991 to 2020.
   - Added before any result, when writing the tests: the weather record starts on 1990-10-01, so a shifted window that would start before that date cannot be computed and is left out of the normal (for a window of a little over two years, the shifts ending in 1991 and 1992).
   - Clarified before any result: the window is shifted by whole years in either direction, so the normal is the mean over every window that ends in 1991 to 2020 and lies inside the record, the fire's own window included when it ends in those years. This matches the registered water-year normal, which also includes the fire's own years. The 24-month reading follows the same rule, by the year in which its window ends.
3. **The registered measure at the cell that holds the centroid.** Added before any result of the rain model or of these rows, on a finding from building the weather: for five fires (THOMAS, ALAMO, EL DORADO, POWER, COYOTE) the stored centre-cell series is the gridMET cell next to the one that holds the fire's centroid, one cell to the north or east. The Nov 8 download asked Earth Engine for the centroid at gridMET's nominal scale without naming gridMET's own grid, so the value came from the cell under the centre of a pixel on Earth Engine's default grid. This row refits stage 2 with the registered measure (the same two water years) taken from the centroid's own cell for every fire. H3 as registered, and version (f), keep the stored series.

## 6. Outputs

`data/results_v2/rain/`: the fire-wide weather by water year next to the centre-cell values, one coefficient table for every version and measure (estimate, cluster-robust and two-way standard errors, bootstrap p and interval, point-years, points, fires, clusters), the H3 robustness rows, a manifest. No figure is planned.

# Limits of the sensor corrections

Facts recorded as they were decided, for the Limits section of the findings (`docs/findings.md`). Every number is reported against the tolerance pre-set in my written plan for the second round of analysis (kept outside the repository; decision D5 in `docs/deviations.md`): 0.005 for a vegetation group's mean gap, 0.01 for a fifth of level, 0.01 for the MODIS step; nothing is re-scored. Entries with the full detail are in `docs/deviations.md`.

## NBR: index-level map (decided after the first analysis, kept after the band-level checks)

Landsat 8 = 0.02164 + 0.97795 x stored NBR for summers through 2012, one pooled line fitted on 260,551 Landsat 7 and 8 pairs from 2013 to 2016, with Landsat 5 treated as Landsat 7.

- Passes: leave one cluster out, leave one year out, years since fire, fifths of level, freshly burned land, Landsat 8 against 9.
- Fails: other years in 2019 (+0.0067 forest, +0.0053 shrubland; 2017 and 2018 within 0.005). The gap grows with the year as Landsat 7's orbit drifts (+0.014 to +0.038 in 2020 and 2021).
- Fails: MODIS end to end for shrubland (corrected step -0.0176, 95% interval -0.0352 to -0.0003); forest passes (-0.0000); all fires inconclusive (-0.0089). Without the drought years 2013 to 2016, or with rain in the model, the shrubland step is about -0.008 and inconclusive.
- The band-level alternative (four candidates) was not better: every candidate missed freshly burned forest (-0.011 to -0.016) and the lowest fifth of freshly burned land (-0.013 to -0.014), and left the MODIS shrubland step at -0.020 to -0.021.

## The 2012 to 2013 switch after the correction (full rerun of the recovery analysis)

The sensor-switch check compares the change in the recovery index across the 2012 to 2013 switch with its change in a typical year, in older fires.

- Forest: the jump is now -0.019 (p 0.040); it was -0.003 (p 0.84) on uncorrected NBR.
- Older shrubland: the drop is unchanged by the correction, -0.272 (p 0.006) against -0.267 (p 0.013) before, so it is not a sensor artifact.
- All older fires: -0.161 (p 0.001) against -0.150 (p 0.009). The era term of the hazard models is unchanged (shrubland 1.85, p 0.059).

## NDVI: pooled band lines, adopted as an override

Each Landsat 5 and 7 scene's red and NIR are mapped to the Landsat 8 scale by lines fitted per band (Landsat 7 to 8 on 2013 to 2016, Landsat 5 to 7 on 1999 to 2011, Landsat 5 chained), NDVI is computed per scene and the summer median taken. No BRDF normalization. The selection rule did not select this candidate; I adopted it knowing the failures below.

Cells failing the pre-set 0.005 tolerance (held-out gap, mapped older satellite minus reference):

| Link | Cell | Gap |
|---|---|---|
| Landsat 5 to 7 | forest, leave one cluster out | +0.0061 |
| Landsat 5 to 7 | forest, leave one year out | +0.0058 |
| Landsat 5 to 7 | burned forest, years 1 to 3 after fire | +0.0179 (raw gap -0.0163) |
| Landsat 7 to 8 | shrubland, leave one cluster out | -0.0067 |
| Landsat 7 to 8 | shrubland, leave one year out | -0.0065 |
| Landsat 7 to 8 | burned shrubland, 4 to 10 years after fire | -0.0088 |
| Landsat 7 to 8 | burned shrubland, 11 years and over | -0.0066 |

Other checks of the adopted NDVI:

- Other years, Landsat 7 mapped against 8: forest +0.0046, +0.0006, +0.0059 and shrubland -0.0073, -0.0076, -0.0022 in 2017, 2018, 2019.
- MODIS end to end, with the trend term: all fires -0.0168 (fail), forest -0.0118 (fail), shrubland -0.0221 (fail). The stored NDVI it replaces: +0.0285 (fail), +0.0457 (fail), +0.0116 (inconclusive). Without the trend term: all fires -0.0046 (inconclusive), shrubland -0.0006 (pass), forest -0.0088 (inconclusive).
- At very dark pixels the mapped red can turn negative (the chained Landsat 5 red line is negative below a raw red of 0.0112), which pushes a scene's NDVI above 1. Five point-summers have a corrected summer NDVI above 1 (1.0009 to 1.0170), at three deep-shadow burned points of the HONEYDEW fire.
- Clip rule, which I set: every corrected NDVI value is clipped to the range -1 to 1 after the band correction. It changes those five point-summers and no other: point `b_0033` in 1996 (1.0031) and point `b_0737` in 1997 (1.0011), both before the pre-trend window; point `b_0085` in 1996 (1.0009, before the pre-trend window), 2001 (1.0066, a baseline summer) and 2011 (1.0170, post-fire year 8). One kept burned point therefore has a clipped baseline summer and a clipped post-fire summer in the NDVI robustness check.

How far the corrected NDVI moves from the stored NDVI (a check added after the build; kept points, summers through 2012; `data/results_v2/ndvi_change_check/`). It was rerun on the new kept sample (42,000 kept points with a summer through 2012, 41,991 before): no number below changed, and the list of 1,169 points is the same list.

- Typical change +0.042 (median; +0.056 in forest, +0.022 in shrubland); 1st to 99th percentile -0.039 to +0.109; extremes -0.197 and +0.293.
- 8,062 point-summers (2.1%) at 3,003 points change by more than 0.10, almost all upward, and 322 at 154 points by more than 0.15. They concentrate in forest, in summers seen by Landsat 5 only, in the HONEYDEW fire (43% of them) and at dark pixels: 44% of point-summers with a median raw red under 0.015 change by more than 0.10, against 0.1% where red is 0.03 or more.
- 1,169 kept points (764 burned, 405 controls) have a change over 0.10 in a baseline summer or in a summer that decides a burned point's year-3 or year-15 NDVI status. A robustness row added after the build reports the NDVI results with those points left out.

Stored NDVI (Landsat 5 and 7 bands adjusted with the Earth Engine tutorial's coefficients) remains available in the stored-NDVI build (the row "builds 6 and 10" of `data/results_v2/robustness.csv`).

## The kept sample (which NDVI the screens read)

At first the two NDVI inclusion screens (a baseline NDVI at or below 0; mean NDVI over years -6 to -1 below 0.20) and the rule that leaves control summers at or below 0 out of the NDVI trend fit read the stored NDVI. That NDVI carries the Earth Engine tutorial's band coefficients for Landsat 5 and 7, so published numbers decided which points pass. My rule, decided before any result under it existed: they read the corrected NDVI. The NBR rules still read the original NBR.

- The kept sample is 54,087 points (29,648 burned, 24,439 controls). It is the registered sample except for 21 points: 15 enter (3 burned, 12 control) and 6 leave (2 burned, 4 control). The list is `calibration/ndvi_screen_changes.csv`, and the build stops unless the difference from the archived sample is exactly that list.
- By fire: COUNTY (shrubland, recent) gains 3 burned and 9 control points; RICO (shrubland, older) gains 3 controls and loses 2; CUB COMPLEX (CUB) (forest, older) loses 2 burned and 1 control; DONNELL (forest, recent) loses 1 control. Four of 36 fires and four of 33 clusters.
- All 21 points sit at the 0.20 cutoff. Entering points have a stored six-summer mean of 0.194 to 0.200 and a corrected one of 0.200 to 0.216; leaving points 0.201 to 0.221 stored and 0.183 to 0.199 corrected. None is moved by the nonpositive-baseline screen, and the same 9 control summers are left out of the NDVI trend fit under either reading.
- Which side of the cutoff these points fall on now depends on the NDVI correction, which is itself an override that failed the pre-set tolerance in seven cells (above).
- Effect on results, against the results under the registered screens (`data/results_v2_registered_screens_2026-11-17/`; table `data/results_v2/comparison_registered_screens.csv`): 1 of 1,505 rows is flagged, the distance coefficient of the six-summer-baseline row changing sign at zero (-0.00006 to +0.00005). No p-value crosses 5%, no estimate moves by more than 0.03 of half its earlier interval, and no verdict on H1 to H5 changes. The largest single change is COUNTY's fire effect, 0.559 to 0.571.
- The stored-NDVI build (builds 6 and 10) still screens on the stored NDVI and keeps the registered sample. The builds with era-consistent cutoffs and with the registered cutoffs on the corrected scale (rows "build 1" and "build 2" of `robustness.csv`) already read the corrected NDVI and are unchanged.

## The tolerance itself

My statement: the 0.005 tolerance was set in error. It was a quarter of the year-to-year noise, not a published standard, and no published standard for it exists. All results remain reported against the pre-set 0.005 as they came out.

## Weather (rain model)

Found while building the fire-wide weather for the rain model (`data/results_v2/rain/weather_centre_check.csv`):

- For five fires (THOMAS, ALAMO, EL DORADO, POWER, COYOTE) the stored centre-cell series is the gridMET cell next to the one that holds the fire's centroid, one cell to the north or east. The Nov 8 download asked for the centroid at gridMET's nominal scale without naming gridMET's own grid. At the centroid's own cell the registered rain measure would be 122.0 instead of 127.8 for COYOTE, 53.3 instead of 48.2 for EL DORADO, 88.2 instead of 84.2 for THOMAS, 135.4 instead of 134.5 for POWER and 90.0 instead of 90.3 for ALAMO. H3 as registered keeps the stored series; a robustness row with the centroid's own cell gives +0.0051 per 10 points (p 0.61) against +0.0056 (p 0.57).
- For the other 31 fires the stored series equals the centroid's cell on every day but one: gridMET marks September 12 to 30, 2026 as provisional and has revised the temperatures of September 30 since Nov 8 at 29 of them (minimum by up to 1.9 deg C, maximum by up to 2.8 deg C; precipitation unchanged). The stored series is kept, so the centre-cell and fire-wide series are of two download dates for that one day.

## The risk maps' training fires: the in-sample check (added after the results)

- **What it asked.** How different is the frozen logistic's risk at a training fire's points from the risk of a model that never saw that fire? At each training fire's kept burned points, the frozen fit was compared with the same fit (same code, labels, weights and cutoffs) refitted without the fire's cross-validation fold, in each of the five fold assignments (`docs/in_sample_check_spec.md`).
- **The rule, which I set before the result.** "Essentially unchanged" if every fire, in every one of the five repeats, has a rank correlation of at least 0.99 and a top-20% overlap of at least 0.95.
- **The reading: not essentially unchanged.** 27 of the 36 fires fall short in at least one repeat, 76 shortfalls in all.
  - Over the 36 fires and five repeats, the Spearman correlation within a fire is 0.9677 at its lowest (median 0.9986).
  - The top-20% overlap by area weight is 0.831 at its lowest (median 0.959).
  - The largest difference in risk at any point is 0.2194; the median of the fires' median differences is 0.0110.
- **What was done.** The training fires' risk maps show held-out predictions by default: at each pixel, the mean of the model validation's fits that held the fire out (my decision; they are the validation's own fits since a later addendum to `docs/risk_map_predictions_spec.md`).
  - The frozen fit's in-sample prediction is kept beside it under its own name.
  - The external fires' maps show the frozen fit, out-of-sample.
  - Sources: `data/exports/risk_maps/in_sample_check.md`, and `docs/risk_map_predictions_spec.md` with its addendum on the training fires' held-out risk.

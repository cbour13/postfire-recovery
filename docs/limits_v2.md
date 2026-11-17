# Limits of the sensor corrections (working list for the findings draft)

Facts recorded as they were decided, for the limits section of the Phase 7 findings. Christian approves the final text. Every number is reported against the tolerance pre-set in plan brief v13 (0.005 for a vegetation group's mean gap, 0.01 for a fifth of level, 0.01 for the MODIS step); nothing is re-scored. Dated entries with the full detail are in `docs/deviations.md`.

## NBR: index-level map (decided Nov 10, kept on Nov 16)

Landsat 8 = 0.02164 + 0.97795 x stored NBR for summers through 2012, one pooled line fitted on 260,551 Landsat 7 and 8 pairs from 2013 to 2016, with Landsat 5 treated as Landsat 7.

- Passes: leave one cluster out, leave one year out, years since fire, fifths of level, freshly burned land, Landsat 8 against 9.
- Fails: other years in 2019 (+0.0067 forest, +0.0053 shrubland; 2017 and 2018 within 0.005). The gap grows with the year as Landsat 7's orbit drifts (+0.014 to +0.038 in 2020 and 2021).
- Fails: MODIS end to end for shrubland (corrected step -0.0176, 95% interval -0.0352 to -0.0003); forest passes (-0.0000); all fires inconclusive (-0.0089). Without the drought years 2013 to 2016, or with rain in the model, the shrubland step is about -0.008 and inconclusive.
- The band-level alternative (four candidates, Nov 16) was not better: every candidate missed freshly burned forest (-0.011 to -0.016) and the lowest fifth of freshly burned land (-0.013 to -0.014), and left the MODIS shrubland step at -0.020 to -0.021.

## The 2012 to 2013 switch after the correction (Phase 5 rerun, Nov 16)

The sensor-switch check compares the change in the recovery index across the 2012 to 2013 switch with its change in a typical year, in older fires.

- Forest: the jump is now -0.019 (p 0.038); it was -0.003 (p 0.84) on uncorrected NBR.
- Older shrubland: the drop is unchanged by the correction, -0.272 (p 0.006) against -0.267 (p 0.013) before, so it is not a sensor artifact.
- All older fires: -0.161 (p 0.001) against -0.150 (p 0.009). The era term of the hazard models is unchanged (shrubland 1.85, p 0.060).

## NDVI: pooled band lines, adopted as an override (Nov 16)

Each Landsat 5 and 7 scene's red and NIR are mapped to the Landsat 8 scale by lines fitted per band (Landsat 7 to 8 on 2013 to 2016, Landsat 5 to 7 on 1999 to 2011, Landsat 5 chained), NDVI is computed per scene and the summer median taken. No BRDF normalization. The selection rule did not select this candidate; Christian adopted it knowing the failures below.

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
- Clip rule (Christian, Nov 16): every corrected NDVI value is clipped to the range -1 to 1 after the band correction. It changes those five point-summers and no other: point `b_0033` in 1996 (1.0031) and point `b_0737` in 1997 (1.0011), both before the pre-trend window; point `b_0085` in 1996 (1.0009, before the pre-trend window), 2001 (1.0066, a baseline summer) and 2011 (1.0170, post-fire year 8). One kept burned point therefore has a clipped baseline summer and a clipped post-fire summer in the NDVI robustness check.

How far the corrected NDVI moves from the stored NDVI (a check added on Nov 16 after the build; kept points, summers through 2012; `data/results_v2/ndvi_change_check/`):

- Typical change +0.042 (median; +0.056 in forest, +0.022 in shrubland); 1st to 99th percentile -0.039 to +0.109; extremes -0.197 and +0.293.
- 8,062 point-summers (2.1%) at 3,003 points change by more than 0.10, almost all upward, and 322 at 154 points by more than 0.15. They concentrate in forest, in summers seen by Landsat 5 only, in the HONEYDEW fire (43% of them) and at dark pixels: 44% of point-summers with a median raw red under 0.015 change by more than 0.10, against 0.1% where red is 0.03 or more.
- 1,169 kept points (764 burned, 405 controls) have a change over 0.10 in a baseline summer or in a summer that decides a burned point's year-3 or year-15 NDVI status. A robustness row added after the build reports the NDVI results with those points left out.

Stored NDVI (Landsat 5 and 7 bands adjusted with the Earth Engine tutorial's coefficients) remains available in the stored-NDVI build (builds 6 and 10).

## The tolerance itself (Christian, Nov 16)

The 0.005 tolerance for sensor checks was set stricter than published practice, in error. It was based on a quarter of year-to-year noise, not on a published standard, and no such standard exists. All results remain reported against the pre-set 0.005 as they came out.

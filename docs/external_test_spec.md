# Specification: the external test (Phase 11)

**Written on Nov 21, 2026, and committed before the eligible list was built or any external fire was drawn.**

Christian decided rules a to q below on Nov 21, 2026, before any external fire was drawn. The work starts from the frozen tag `frozen-for-external-test` (`docs/freeze.md`), and nothing in it changes the method.

Where a rule leaves a detail open, the more conservative reading is taken and marked **(reading)**, so it can be changed before anything is extracted. Each reading is listed after the rules it belongs to.

## The draw

**a. Eligible fires.** The same written screens as the 36.

**b. Excluded.** The 36 fires, and any fire whose 5 km control ring touches one of the 36 fires' 5 km rings.

**c. Groups.** Forest-older, forest-recent, shrubland-older and shrubland-recent, with the 36 fires' era years and vegetation rule. 5 fires per group.

**d. Order.** Sort each group's eligible fires by MTBS ID, then draw with `numpy.random.default_rng(20261121)`. Record the full seeded order of every group, which is also the replacement order.

**e. Shortfall.** If a group has fewer than 5 eligible fires, take all of them and report the shortfall. Never relax a screen.

Readings for the draw:

- **(reading) The pools are the ones the 36 came from**, as their scripts query MTBS (`USFS/GTAC/MTBS/burned_area_boundaries/v1`):
  - Older: wildfires with an MTBS ID beginning "CA", ignited 2000-01-01 to 2010-12-31, the 150 largest by acres (`extract/build_older_candidates.py`). After its three named exclusions (MINE/OTAY, LICK and LOCKHEED, each with its reason) 147 remain. That pool, with the land-cover, severity and reburn values measured for it on Nov 6, is `extract/candidates_older.csv`, and it is used as saved.
  - Recent: wildfires touching California, ignited 2017-01-01 to 2020-12-31, the 60 largest by acres (`extract/list_recent_candidates.py`). That list was printed and never saved, so it is queried again now. Its land-cover shares, severity hectares and reburn shares are measured with the same rules as the older pool's. The only differences are the 2016 land-cover map, as for the 36 recent fires, and the MTBS perimeters for the reburn step, which come from the saved California layer `data/external/mtbs_ca/mtbs_ca.gpkg`.
  - Taking the same pools keeps the test fires from the population the 36 came from: large fires.
- **(reading) The written screens** are those `docs/plan.md` records for choosing the 36 (lines 81, 113, 128 and 133, and the 77-fire shortlist built on them):
  1. a wildfire with an MTBS ID beginning "CA", whose perimeter lies wholly in California (the rule behind MINE/OTAY's exclusion);
  2. its ignition year's severity mosaic has pixels in classes 1 to 4 inside the perimeter (the rule behind LICK's and LOCKHEED's exclusion);
  3. developed land at most 10% (no developed flag: "skip fires that burned mostly through towns");
  4. not ignited in 2000 or 2001 (no land-cover flag: the 2001 map may already show the burn);
  5. high-severity area at least 100 ha, and full reburn at most 50% (no flag, as the 77-fire shortlist);
  6. reburn within 6 years of ignition at most 10%;
  7. forest share at least 60% for a forest fire, or shrub share at least 60% for a shrubland fire;
  8. a shrubland fire is chaparral-type: shrub is its largest land-cover group, at 50% or more (`extract/check_veg_types.label`).
- **(reading) The screens apply to both eras.** The 18 recent fires of the 36 were chosen before these screens were written, and some do not meet them:
  - ALAMO, THOMAS and APPLE are mixed land cover;
  - RANCH, LAKE and CARR are under 60%;
  - COUNTY reburned 75% within 6 years.

  Applying the written screens to recent candidates too is the stricter reading. It means the recent test fires will be cleaner than the recent training fires; that difference is reported.
- **(reading) A forest fire must also be conifer-type.** Forest is the largest group, at 50% or more, and evergreen forest is at least other forest. All 18 forest fires of the 36 are conifer, and a woodland-type forest fire would be outside them. This is not a written screen; it is the stricter reading of "the same as the 36".
- **(reading) Not applied as screens:**
  - "one fire per cluster": rule h now decides clusters among the external fires;
  - "spread across years and regions": a judgment the 36 were picked by hand with, which the seeded draw replaces.
- **(reading) The 5 km ring** is the whole area within 5 km of the perimeter, the perimeter included, not only the 1 to 5 km band. "Touches" means the two areas intersect, edges included. This excludes more fires than the band alone. It is measured in California Albers (EPSG:3310) on the saved MTBS perimeters (`data/external/mtbs_ca/mtbs_ca.gpkg`).
- **(reading) Era years:** older is ignition in 2000 to 2010 and recent in 2017 to 2020, as `fire_group` is defined (`docs/plan.md`, data dictionary); screen 4 then removes 2000 and 2001. **Vegetation rule:** forest if forest share (evergreen plus other) is at least 50%, else shrubland, on the 2001 map for older fires and the 2016 map for recent ones, as for the 36.
- **(reading) The generator.** One generator, `numpy.random.default_rng(20261121)`, used once per group in the order of rule c: forest-older, forest-recent, shrubland-older, shrubland-recent. Each group's seeded order is `rng.permutation(n)` applied to its eligible fires sorted by MTBS ID. The first 5 in that order are drawn and the rest, in order, are the replacements.
- **(reading) No outcome is read.** Nothing used before the draw reads NBR, NDVI, a recovery index or any result. The screens read only perimeters, dates, acres, land-cover shares, severity hectares and reburn shares.

## When a fire causes trouble

**f.** A fire that fails balance or has too few eligible pixels is replaced by the next fire in its group's seeded order. Record every replacement and why.

**g.** A management code with no rule is treated as management (the point is censored), and the code is logged.

**h.** External fires whose 5 km control rings overlap form one cluster.

**i.** Block size 3,000 m, as frozen.

Readings:
- **(reading) f.** "Too few eligible pixels" is the pipeline's own stop: a severity class with fewer than 250 eligible pixels, or a ring under 1,000. "Fails balance" is the build's stop: not converged, or fewer than 100 effective controls. A replacement takes the next fire in the seeded order that is not already drawn.
- **(reading) h** uses the same 5 km ring and the same "touches" as rule b.
- **(reading) Other stops.** The frozen pipeline also stops on an undated CAL FIRE record from the year after ignition that touches the ring (no rule set) and on a failed scene integrity gate. Neither is covered by f or g. If one happens, I stop and report.

## Success, judged once

**j. Main result.** The frozen logistic on set A against severity alone, scored exactly as in validation. The interaction logistic and constrained boosting are reported beside it. The lead's 95% interval comes from resampling test clusters (9,999 draws, seed 42) and is read on this scale:
- entirely above zero: a gain confirmed, also stated as smaller than, consistent with, or larger than +0.061;
- holds both zero and +0.061: consistent with validation, but no gain can't be ruled out;
- holds zero but not +0.061: weaker than validation, no detectable gain;
- entirely below zero: contradicts validation.

A one-sided p-value is reported beside it.

**k.** Recent shrubland: reported only.

**l.** H1 replicates if it has the same sign with a one-sided p below 0.05, by the registered test. Registered H4: the same rule.

**m.** The common-bar year-15 comparison on the older test fires: estimate and interval, with the control-weight bar as the main result and the equal-weight bar beside it. "Consistent" if the interval holds zero. Stated in advance as a weak test.

**n.** The model on the actual year-15 outcome, older test fires only: reported only.

**o.** Sensor gaps at the new fires: reported against the original tolerances, with no new pass rule.

**p.** No adjustment across j and l; each is judged on its own.

Readings:
- **(reading) j, "scored exactly as in validation".**
  - **Each fire's score.** The primary score is the share of the fire's slow weight caught in the top 20% of its weight (`model/scores.py`). Labels use the frozen cutoffs, and weights are area times the year-3 censoring weight from the frozen model.
  - **The lead.** The mean over test fires of (model minus severity alone).
  - **The interval.** Each of the 9,999 draws resamples the test clusters with replacement, a drawn cluster bringing all its fires. The interval is the 2.5th and 97.5th percentiles of the lead over the draws.
  - **The one-sided p-value** is (1 + the number of draws with a lead at or below 0) / (9,999 + 1).
  - **Severity alone as a ranking.** Points are ordered by their MTBS class, ties shared as the score code shares them.
- **(reading) l, "the registered test".** The wild cluster restricted bootstrap with Webb weights, null imposed, 9,999 draws, seed 42 (`analysis/wild_bootstrap.py`, `analysis/h4.py`), on the test fires' inference clusters. The one-sided p-value in the registered direction (negative for both H1 and H4) is the share of bootstrap t-statistics at or below the observed one. The interval is by test inversion, as registered. No Holm adjustment (rule p).
- **(reading) m.** As in the second round's check a (`docs/followup_checks_2_spec.md`): judged on the year-15 summer, with the mean of years 14 to 16 beside it. The interval is by test inversion with 9,999 Webb draws, the bars frozen from the 36.
- **(reading) n.** The validation's outcome score on the older test fires' settled points (`model/outcome.py`, as `model/validate_v2.py` builds its sample), reported only.
- **(reading) o.** The tolerances of plan brief v13, 5.1 and 5.2: 0.005 for a vegetation group's mean gap and 0.01 for a fifth of level. The gaps come from the new fires' own scenes:
  - Landsat 7 against 8 in 2013 to 2016 after correction;
  - Landsat 5 against 7 in 1999 to 2011, where the older fires have them;
  - Landsat 8 against 9 in 2022 to 2026.

  Reported only.

## One run

**q.** It runs once. A pure code bug that the dry run should have caught is fixed and rerun, and both runs are reported. No method changes, whatever the result.

- **(reading)** The once-only rule starts with the first extraction of a drawn fire. Building the eligible list and the draw are not the run.

## What is committed before anything is extracted

This specification. Then:
- the eligible list (`extract/external_candidates.csv`);
- every screen's verdict for every pool fire;
- each group's seeded order (`extract/external_order.csv`);
- the drawn 20, with any shortfall (`extract/external_fires.csv`).

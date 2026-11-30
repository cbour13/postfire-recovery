# Specification: the external test on 20 new fires

**Written and committed before the eligible list was built or any external fire was drawn.**

I decided rules a to q below before any external fire was drawn. The work starts from the frozen tag `frozen-for-external-test` (`docs/freeze.md`), and nothing in it changes the method.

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
- **(reading) The written screens** are those my original project plan (kept outside the repository) records for choosing the older 18 (lines 113, 128 and 133, which concern the older picks only, and the 77-fire shortlist built on them; line 81 gives the aim for both groups, "skip fires that burned mostly through towns"); an earlier version of it is in the repository's history, commit 86041a6 (`docs/plan.md`, lines 92, 118 and 144). Corrected by amendment 1; for recent fires, amendment 1 replaces them:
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
  - "spread across years and regions": part of the judgment by which the 36 were selected, not at random; the seeded draw replaces it.
- **(reading) The 5 km ring** is the whole area within 5 km of the perimeter, the perimeter included, not only the 1 to 5 km band. "Touches" means the two areas intersect, edges included. This excludes more fires than the band alone. It is measured in California Albers (EPSG:3310) on the saved MTBS perimeters (`data/external/mtbs_ca/mtbs_ca.gpkg`).
- **(reading) Era years:** older is ignition in 2000 to 2010 and recent in 2017 to 2020, as `fire_group` is defined (my original project plan, kept outside the repository, data dictionary); screen 4 then removes 2000 and 2001. **Vegetation rule:** forest if forest share (evergreen plus other) is at least 50%, else shrubland, on the 2001 map for older fires and the 2016 map for recent ones, as for the 36.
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
- **(reading) Other stops.** The frozen pipeline also stops on an undated CAL FIRE record from the year after ignition that touches the ring (no rule set) and on a failed scene integrity check. Neither is covered by f or g. If one happens, the run stops and this is reported.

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
- **(reading) o.** The tolerances of my written plan for the second round of analysis (kept outside the repository), sections 5.1 and 5.2: 0.005 for a vegetation group's mean gap and 0.01 for a fifth of level. The gaps come from the new fires' own scenes:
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

## Amendment 1

**I decided this amendment after the first draw (commit `07e017b`) had been seen. No external fire had been extracted, so no external outcome existed. It was written and committed before the redraw and before any extraction.**

**Why.** A read-only check after the first draw found that the 36 fires' two eras were chosen by different rules.
- **The older 18** were selected by judgment, not at random. They came from the 77-fire shortlist that met the written screens (my original project plan, kept outside the repository, lines 128 and 133; an earlier version of the plan is in the repository's history, commit 86041a6, `docs/plan.md`, lines 92, 118 and 144).
- **The recent 18** were selected first, by judgment, not at random (commit `c473d40`), before those screens existed, by the simpler recipe for choosing fires in my original project plan (lines 81, 107 and 109; an earlier version of the plan is in the repository's history, commit 86041a6, `docs/plan.md`, lines 92, 118 and 144). Seven of them fail the written screens: ALAMO, THOMAS, APPLE, RANCH, LAKE, CARR and COUNTY.
- **The effect.** The first draw applied the written screens to both eras, so the recent test fires would have been cleaner than the recent training fires.
- **The change.** Each era's test fires are now drawn by the rules that era's training fires were actually chosen by.

### 1. Screens by era

This replaces the reading "The screens apply to both eras" for recent fires.
- **Older:** the written screens, unchanged. That is screens 1 to 8 of the readings for the draw, with the conifer-type reading for forest fires.
- **Recent:** the documented recipe.
  - MTBS wildfires ignited 2017 to 2020;
  - among the 60 largest by acres;
  - wholly in California, by screen 1 with its 1 m² tolerance;
  - developed land at most 10% (screen 3).

  There is no type, reburn or cover screen, as for the recent 18. Fires are grouped by the 50% forest rule on the 2016 map.
- **Both eras:** the 5 km ring exclusion of rule b applies.
- **(reading) "Among the 60 largest by acres"** means the first draw's recent pool: the 60 largest wildfires of 2017 to 2020 touching California, as `extract/list_recent_candidates.py` queries them. "Wholly in California" is then a screen on those 60, as screen 1 is on the older pool.
- **(reading) Nothing is re-measured.** The redraw reuses the measurements saved with the first draw: land-cover shares, severity hectares, reburn shares and area outside California. No Earth Engine call is made. The ring touches are recomputed from the saved MTBS perimeters and must match the first draw's, or the redraw stops.
- **(reading) "Wholly in California" keeps the other part of screen 1,** an MTBS ID beginning "CA".
- **(reading) No severity screen.** The recipe has none. All 60 recent pool fires have severity pixels, so it would remove none. Rule f's stops still apply after extraction.

### 2. A breakdown by ecoregion, reported only, declared before the redraw

Every result under rules j to o is also given for the test fires inside the three EPA Level III ecoregions that hold all of the 36 fires' shrubland fires, beside the full set:
- 6, Central California Foothills and Coastal Mountains;
- 8, Southern California Mountains;
- 85, Southern California/Northern Baja Coast.

The ecoregions are those of the US Level III shapefile, `data/external/epa_eco_l3/us_eco_l3.shp`.

- **Placement** (my decision, made before the redraw). Each fire is placed by a representative point of its MTBS perimeter: a point guaranteed to lie inside it (shapely's representative point, in EPSG:3310). This holds for the 36 and the test fires alike.
  - Placed this way, the 36's 17 shrubland fires lie in these three ecoregions: 6, 9 and 2 fires.
  - Placed by centroid, as `model/regions.py` places fires for the model's region check, RANCH falls in 78, Klamath Mountains/California High North Coast Range, which holds 50.6% of its perimeter. The shrubland would then span four ecoregions.
- **Correction.** The log entry on the external test's specification and draw (`docs/deviations.md`) says the first draw's fires were placed by their centroids. The code used representative points.
- **(reading) Clusters in the subset** are rule h's clusters among the fires inside. A cluster member outside the three ecoregions is left out.
- **(reading) Few clusters.** Where the subset has fewer than 3 clusters, an interval by test inversion is not possible (`external_test/frozen_pipeline.interval_possible`), and the estimate is reported alone.
- **Reported only.** The breakdown changes no rule and no verdict.

### 3. Rule j, a second reference

The lead is also read against the 29-fire validation value: the logistic on set A without the seven recent fires that fail the older fires' written screens (ALAMO, THOMAS, APPLE, RANCH, LAKE, CARR, COUNTY), +0.034 (-0.009 to 0.077). It comes from `data/results_v2/without_seven/table.csv` (`docs/without_seven_spec.md`) and is read beside +0.061.
- +0.061 stays the committed benchmark, and rule j's scale is unchanged.
- **(reading)** Beside rule j's statement, the interval is also stated as smaller than, consistent with, or larger than +0.034, in the same way as for +0.061.

### 4. The redraw

The redraw starts from scratch, with `numpy.random.default_rng(20261121)`, exactly as rule d and its reading commit:
- the groups in rule c's committed order: forest-older, forest-recent, shrubland-older, shrubland-recent;
- each group's eligible fires sorted by MTBS ID;
- the first 5 in each group's seeded order drawn.

What to expect, stated before the redraw:
- **Forest-older** has the same list and is drawn first, so its order comes out as before.
- **Shrubland-older** also keeps its list. But it takes the generator after forest-recent, whose list changes, so its order may change.

The first draw's files are kept unchanged and moved to `extract/external_draw_1_superseded/`, with a note marking them superseded. The new draw takes the canonical names. Both draws are logged in `docs/deviations.md`.

### 5. Line 27 corrected

Line 27 read: "are those `docs/plan.md` records for choosing the 36 (lines 81, 113, 128 and 133, ...)". Lines 113, 128 and 133 of my original project plan (kept outside the repository; an earlier version of it is in the repository's history, commit 86041a6, `docs/plan.md`, lines 92, 118 and 144) concern the older picks only, and the line now says so.

### What is committed before anything is extracted, after this amendment

- this amendment;
- the first draw's files, marked superseded;
- the redraw's eligible list, with every screen's verdict, which screens apply to each fire, and each pool fire's ecoregion;
- each group's seeded order;
- the drawn fires, with any shortfall;
- the clusters.

## Amendment 2

**I decided this amendment after the redraw (commit `323f7f5`) and before any extraction. No external fire has been extracted and no external outcome exists. It was written and committed before the extraction started.**

**Why.** Amendment 1's wording for the breakdown was imprecise. It compared every test fire, forest or shrubland, with the three ecoregions of the 36's shrubland fires. The intent is to compare each test fire with the ecoregions of the 36's fires in its own vegetation group.

### The breakdown, restated

This replaces the first sentence of amendment 1, section 2, and nothing else. Every result under rules j to o is also given, beside the full set, for the test fires that lie inside an ecoregion holding one of the 36's fires of their own vegetation group:
- **A shrubland test fire** is inside if it lies in ecoregion 6, 8 or 85, as before.
- **A forest test fire** is inside if it lies in one of the six ecoregions that hold the 36's forest fires:
  - 1, Coast Range (1 of the 36's forest fires);
  - 4, Cascades (2);
  - 5, Sierra Nevada (9);
  - 8, Southern California Mountains (1);
  - 9, Eastern Cascades Slopes and Foothills (1);
  - 78, Klamath Mountains/California High North Coast Range (5).

The vegetation group is the fire's group in the draw (the 50% forest rule). Placement is unchanged: the representative point of the MTBS perimeter, for the 36 and the test fires alike.

**The drawn fires.** 15 of the 20 are inside:

| Group | Inside | Outside |
|---|---|---|
| Forest-older | LIME COMPLEX (TELEPHONE), BLUE 2, CANOE, TEHIPITE, FREDS | none |
| Forest-recent | HAYPRESS, STONE, CZU AUG LIGHTNING, ISLAND | WALLBRIDGE (ecoregion 6) |
| Shrubland-older | HORSE, PERKINS, SESNON | WHITE, CLOVER (ecoregion 5) |
| Shrubland-recent | DOLAN, INDIA, KINCADE | STEELE (ecoregion 9), COLES FLAT (ecoregion 14) |

A replacement under rule f is placed by the same rule, from its ecoregion in `extract/external_order.csv`.

**Not changed.** The draw, the screens, rules a to q, amendment 1's other sections and their readings all stand. The column `in_shrubland_ecoregions` in the draw's files keeps amendment 1's meaning; the breakdown is computed from `eco_l3_code` and the vegetation group.

## Amendment 3

**I decided this amendment after extraction and the integrity checks and before any outcome. No external outcome has been computed: no recovery index was read, and the analysis step and the evaluation have not run. It was written and committed before the points and build steps were rerun.**

**Why.** The integrity stage flagged four things before any outcome (the log entry on amendment 2, the extraction and the integrity checks, in `docs/deviations.md`): what rule g does with code 1116, and three fires that lie outside what the 36 hold.

### a. FACTS code 1116 is a fire code

Code 1116, "Wildland Fire Use", is classed with its family (1117 to 1119) as fire, not management, because it is the fire's own record. Applied as management under rule g, it was the first management event at 609 of CLOVER's 1,000 burned points, 567 of TEHIPITE's and 3 of BLUE 2's.
- Codes 4344 and 4395 stay management under rule g, as do the other seven codes with no rule: 2360, 4411, 6080, 6101, 6102, 6131 and 6450.
- **(reading)** As for 1117 to 1119, a 1116 record does not join the combined perimeter layer, where only the prescribed-burn codes 1111 to 1113 go. It counts neither as management nor as a reburn.
- The points and build steps are rerun for this, through the rule g wrapper (`external_test/rule_g.py`), which leaves every frozen file unchanged. Nothing is extracted again.

### b. CLOVER keeps the frozen date rule; a second reported-only breakdown

CLOVER keeps the frozen date rule: its summer of 2008 is year 1.

Declared now, reported only: every result is also given without CLOVER, SESNON and ISLAND, the three fires flagged at integrity before any outcome.
- **CLOVER** ignited before June 1, with fire records to September 30 of its ignition year.
- **SESNON** passes balance at the floor with a largest standardized difference of 0.77, beyond any of the 36.
- **ISLAND** has 35 kept burned points with a natural record at year 3.

Readings:
- **(reading)** This is a breakdown of the full set: the 20 fires as run, less the three. It is not crossed with the ecoregion breakdown of amendment 2.
- **(reading)** Rule h's clusters in it are those among the 17 fires left.
- **(reading)** "Every result" covers rules j to o, as for the ecoregion breakdown.

### c. Labeled points per fire

Reported only: each fire's score is given with its number of labeled points.

### Not changed

Rules a to q, the draw, amendments 1 and 2 and their readings all stand. The list as run has one replacement under rule f: LOYALTON for COLES FLAT (`extract/external_replacements.csv`). LOYALTON lies in ecoregion 5 and is outside the ecoregion breakdown, as COLES FLAT was.

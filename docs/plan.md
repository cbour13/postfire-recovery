<!-- Exported from Christian's Claude doc "Post-Fire Recovery Analysis: 7-Day Build Plan". Don't edit by hand: this file is replaced with each new export. -->

# READ FIRST (for Claude Code)

- **Plan version 4**, exported 2026-11-07 from doc revision 205. It replaces version 3.
- This file is a snapshot of Christian's plan. He replaces it whenever the plan changes; the newest version always wins over anything you remember.
- `- [x]` items are done. The indented notes under an item say what was actually done or decided. `- [ ]` items are not done.
- "Decision for you" means the decision belongs to Christian. Never make it yourself; stop and ask.
- The architecture diagram is an image in the original and is not included here. The Warehouse schema and Data dictionary sections have not been updated for versions 2 to 4; where they disagree with the day-by-day steps, the steps win.
- **Premise:** the project studies how land recovers on its own. Anything a person did to the land after the fire (planting, seeding, salvage logging, site preparation, herbicide) ends that point's natural record.

## Changes since version 3

Christian approved all of these on Nov 7. Every analysis decision for Days 1 to 5 is now locked; log any deviation.

- **Management censoring (new, Day 1 and Day 4).** Record each point's first post-fire management year from the Forest Service FACTS database (planting, seeding, salvage, site preparation, herbicide). Burned points are censored from that year, like reburns; a control in a recorded harvest drops out of the control trend from that year. In forest fires, drop points on private land (outside CAL FIRE's public ownership layer). Correct the resulting bias with inverse-probability-of-censoring weights (one yearly censoring model for reburn and management), repeat main results on national park and wilderness land only (PAD-US), and add a tipping-point analysis.
- **Day 1 additions.** PAD-US park/wilderness flag per point; check that no two fires' burned areas or control rings overlap.
- **Day 2 sensors.** From 2013 on, leave out Landsat 7 except for the overlap check. Measure the overlap gap separately for burned and unburned surfaces; adjust Landsat 5/7 only if the gap exceeds the controls' normal year-to-year noise. Flag summer 2012 (Landsat 7 only) and check results without it.
- **"Slow" rule.** RI at year 3 below the cutoff that best predicts no recovery by year 15 in the older fires, tuned inside training folds with the one-standard-error rule, with inverse-probability-of-censoring weights for points censored before year 15. Robustness: still below the fire's own threshold at year 3. Bootstrap the labels.
- **Baseline screen.** Mean NDVI below 0.2 or mean NBR below 0.1 over all 6 pre-fire summers. Rerun at 0.05 and 0.15; add a robust (Huber) regression check.
- **Gaps.** No gap filling (no MCMC). The 2-summer recovery rule skips gap summers; recoveries spanning a gap are interval-censored.
- **Disturbance flag.** Robustness check only, not in the main analysis; requires the drop to last 2 summers.
- **Pre-trend response.** Report pre-trends with confidence intervals and Rambachan-Roth sensitivity bounds; never drop fires based on the test. Plot by severity too.
- **Inference rules (new Day 4 item).** Bootstrap the whole pipeline by fire (re-estimate trends, thresholds and labels each draw); Holm adjustment for pre-specified main hypotheses; report confidence intervals and minimum detectable effects; severity effects are associations.
- **Conley.** Bartlett kernel; cutoffs at half, one and two times the residual correlogram range, by vegetation group; robustness only.
- **Time to recovery.** Interval-censored, censoring-weighted Kaplan-Meier; the discrete-time hazard model uses a complementary log-log link.
- **Cross-check.** LandTrendr on 2 or 3 fires chosen at random in advance; compare rankings.
- **Day 5.** Use case is "within about a year of the fire". Four models (adds L2-penalized logistic) with nested grouped CV. Main score: within-fire, area-weighted budget recall at 20%, plus the 10% to 40% curve; also within-fire and pooled AUC, Brier score, corrected resampled t-test. Folds: StratifiedGroupKFold, 6 folds x 5 repeats, plus leave-one-region-out and an older-to-recent holdout.
- **New data sources.** FACTS, CAL FIRE public ownership, PAD-US (in the data table and Sources).

---

# Post-Fire Recovery Analysis: 7-Day Build Plan

Oct 27, 2026 · @lord

Measure how fast vegetation returns after about 36 California wildfires (half of them from 2000 to 2010, so recovery can be followed for up to 24 years), explain why some areas recover faster, and predict which areas need replanting, all from free public data in 7 days and about 37 hours. It shows the core skills analytics and data science roles screen for (SQL, data cleaning, experiment-style comparison, time series, machine learning, and a BI dashboard), plus a field-data design that ties it straight to Faster Forests.

## How it fits together

&#91;embedded content: system architecture · 4 sources, 1 warehouse, 3 outputs\]

Public fire, satellite and weather data land in one DuckDB warehouse, and the analysis, model and dashboard all read from its tested marts. The dashed boxes are the Faster Forests extension: their field checks would join the same warehouse. Everything is free: Python, Earth Engine (noncommercial), DuckDB, pandas, statsmodels, wildboottest, lifelines, scikit-learn, Tableau Public and GitHub.

## The question and the data

The question: after a California wildfire, which burned areas regreen on their own within 3 years, which fall behind and are candidates for replanting, and how long does full recovery take?

**How you measure recovery.** The main measure is NBR (Normalized Burn Ratio), computed from a satellite's near-infrared and shortwave-infrared bands:

**NBR = (NIR − SWIR2) ÷ (NIR + SWIR2)**

For each sample point, take one value per year: the median of cloud-free Landsat scenes from June 1 to August 31. The baseline is the mean of the logs of the 3 summers before the fire (a geometric mean), matching how the control trend is computed; a point with any baseline summer at or below 0 is dropped. Dry and wet years move greenness everywhere, so you also sample unburned control points 1 to 5 km outside each fire. The recovery index for year t compares a burned point with its fire's controls:

**RI(t) = \[NBR(t) ÷ NBR(pre)\] ÷ \[NBR\_ctrl(t) ÷ NBR\_ctrl(pre)\]**

NBR\_ctrl(t) ÷ NBR\_ctrl(pre) is the fire's control trend, estimated rather than averaged. Regress log NBR of the fire's control points on a fixed effect for each control point and each year, with controls weighted to match the fire's burned points on elevation, slope, northness, pre-fire NBR and land cover (entropy balancing). The burned-point targets use area weights: each burned point counts in proportion to its severity class's hectares in the fire divided by the points sampled in that class, so controls match the burned area rather than the severity-stratified sample. The trend is exp(year effect for t − mean year effect over the 3 baseline summers). Each control's own fixed effect means controls entering or leaving don't move the trend, and a control drops out from the year it burns. RI = 1 means back to the pre-fire level, relative to unburned land that same year. "Recovered" is set from your control points. Compute the same index for every control point, against its fire's control trend: unburned land hovers around 1, and the spread shows normal year-to-year noise. A burned point counts as recovered when its RI is at or above the weighted 10th percentile (same control weights as the trend) of its own fire's control RI (partially pooled, below), meaning it is indistinguishable from unburned land, and stays there for 2 summers in a row, so one wet year doesn't count. The NDVI version gets its own threshold, set the same way. This follows Martín-Ortiz et al. (2026): an empirical threshold from each fire's own unburned controls, and recovery counted only once it persists. So the threshold is computed per fire, and a point that first reaches it in 2026 counts as not yet recovered (censored), because its second summer isn't observed. "Slow" (decided Nov 7): RI at year 3 below the cutoff that best predicts no recovery by year 15 in the older fires. It means "won't recover on its own", which a plain year-3 rule can't capture, since almost every high-severity conifer point is unrecovered at year 3. Treat the cutoff like any tuned setting: choose it inside the training fires only, check how much it moves across different groupings of fires, and among cutoffs within one standard error of the best, take the more conservative one. Points censored before year 15, by reburn or management, are weighted by the inverse probability of staying uncensored. As robustness, also label "slow" as still below the fire's own threshold at year 3. Bootstrap the labels, recomputing thresholds in each draw, and report how many are unstable. Justify the choice in the README.

**Partial pooling for fires with few controls.** Each fire's threshold is blended with the pooled threshold (all fires' control points together), weighted by how precisely the fire's own threshold is estimated. A fire with many controls keeps nearly its own value; one with few moves toward the pool, so no cutoff for "too few" is needed:

**Partially pooled threshold: τ̂\_f = w\_f · τ\_f + (1 − w\_f) · τ\_pool,   where w\_f = σ²\_between ÷ (σ²\_between + SE\_f²)**

- τ\_f: the fire's own weighted 10th percentile of control RI
- SE\_f: its standard error, from resampling spatial blocks of the fire's control points about 1,000 times and recomputing the weighted percentile. Set the block size from the controls' correlogram, the distance at which their correlation fades (1 km as a starting guess); blocks rather than single points, because nearby controls aren't independent
- σ²\_between: how much true thresholds differ between fires, estimated as the variance of the τ\_f values minus the average SE\_f²; if that comes out zero or negative, set it to zero, which gives every fire the pooled threshold
- τ\_pool: the weighted 10th percentile of all control RI, pooled across fires

This is an empirical Bayes (shrinkage) estimate. It stabilizes the threshold only: the yearly control trend inside each fire's recovery index still comes from that fire's own controls.

**Optional upgrade: a full Bayesian hierarchical model.** Model each fire's control RI with its own distribution, whose parameters are drawn from a shared distribution across all fires, and fit it with MCMC (PyMC or Stan). Each fire's threshold is the 10th percentile of its fitted distribution. Fires with few controls borrow strength from the others, as in partial pooling, and the uncertainty in each threshold carries through to recovery times. Costs: priors to choose and defend, convergence checks (trace plots, R-hat), and longer run times. Report it alongside the partial pooling result.

**Required robustness check: NDVI.** Compute the same recovery index with NDVI, from the red and near-infrared bands, and repeat every main analysis with it. NDVI responds to any green plants, so it usually shows recovery sooner than NBR ([Hislop et al. 2018](https://www.mdpi.com/2072-4292/10/3/460)).

**NDVI = (NIR − Red) ÷ (NIR + Red)**

State the main limit plainly: neither index measures trees directly. A conifer forest that turned into shrubland can look "recovered," especially in NDVI. That forest-to-shrub conversion is the problem restoration work targets.

**The data, all free:**

| Dataset | What you use | Where |
| --- | --- | --- |
| [MTBS burned area boundaries](https://developers.google.com/earth-engine/datasets/catalog/USFS_GTAC_MTBS_burned_area_boundaries_v1) | Fire perimeters, ignition date, acres, fire type; 1984 to 2024 | Earth Engine `USFS/GTAC/MTBS/burned_area_boundaries/v1` |
| [MTBS burn severity mosaics](https://developers.google.com/earth-engine/datasets/catalog/USFS_GTAC_MTBS_annual_burn_severity_mosaics_v1) | 30 m severity class: 1 unburned to low, 2 low, 3 moderate, 4 high | Earth Engine `USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1`, band `Severity` |
| Landsat 5, 7, 8 and 9, Collection 2 Level 2 | Surface reflectance for NDVI and NBR; 30 m; Landsat 5 from 1984, 7 from 1999, 8 from 2013, 9 from late 2021 | Earth Engine `LANDSAT/LT05/C02/T1_L2`, `LANDSAT/LE07/C02/T1_L2`, `LANDSAT/LC08/C02/T1_L2` and `LANDSAT/LC09/C02/T1_L2` |
| SRTM elevation | Elevation, plus slope and aspect from `ee.Terrain.products` | Earth Engine `USGS/SRTMGL1_003` |
| [Open-Meteo](https://open-meteo.com/) historical weather | Daily rain and temperature at each fire | Web API, free for non-commercial use, no key |
| CAL FIRE fire perimeters (FRAP) | Fire perimeters (firep25\_1) and prescribed burns (rxburn25\_1), April 2026 release; adds small fires and California's 2024 and 2025 fires for the reburn checks | File Geodatabase download (fire251gdb.zip) from CAL FIRE's fire perimeters page |
| Forest Service FACTS activities | Outlines and dates of planting, seeding, salvage logging, site preparation and herbicide treatment on national forests; used to censor managed points | Activity FACTS Common Attributes, data.gov (shapefile, geodatabase, GeoJSON) |
| CAL FIRE public land ownership | Federal, state, local and conservation land; land outside it is private, which is dropped in forest fires | California Land Ownership (FRAP), data.gov |
| PAD-US | National parks and wilderness areas, where planting and salvage don't happen; used for a robustness check | USGS Gap Analysis Project download |

**Which fires.** Use two groups, about 36 California wildfires in total. The **recent group** is your 18 fires from 2017 to 2020, with 6 to 9 summers of recovery by 2026. The **older group** is about 18 fires that started in 2000 to 2010, chosen from a pool of 147 candidates, with 16 to 24 summers by 2026: long enough to see full recovery, or its absence. Both groups mix shrubland and forest fires, and skip fires that burned mostly through towns, where rebuilding distorts greenness. The year-3 analyses use all 36 fires. Older fires are more likely to have burned again since, so Day 0 measures how much of each fire burned again, using both MTBS and CAL FIRE perimeters.

Scale: about 36 fires × 2,000 points × 12 to 30 summers (6 before the fire) is roughly 1.4 million point-year rows, still easy for DuckDB on a laptop.

## Day 0, tonight (about 2 hours)

Goal: accounts ready, Earth Engine working from Python, and a shortlist of fires.

- [x] Register a Google Cloud project for noncommercial Earth Engine use. Do this first, in case verification takes time. The default Community tier gives 150 compute-hours a month, far more than this project needs.

  **Done.** Registered the Cloud project for noncommercial Earth Engine use; its project ID is in the `ee.Initialize` line of `extract/check_veg_types.py`. The first run failed with "not registered" until registration went through.
- [ ] Create free accounts on GitHub and Tableau Public.

  **GitHub done** (account cbour13). Tableau Public isn't confirmed yet.
- [x] Create a repo called `postfire-recovery` with folders `extract/`, `sql/staging/`, `sql/marts/`, `sql/tests/`, `analysis/`, `model/`, `field/`, `dashboard/` and `docs/`.

  **Done.** The repo is [github.com/cbour13/postfire-recovery](https://github.com/cbour13/postfire-recovery), with every folder above (each holds a `.gitkeep`). `CLAUDE.md` sets the rule Claude Code follows: you make every analytical decision. First push was Oct 29. `docs/plan.md` isn't exported yet.
- [x] Set up a Python virtual environment and install `earthengine-api pandas pyarrow duckdb geopandas shapely requests statsmodels wildboottest lifelines eemont geemap lonboard scikit-learn matplotlib`.

  **Done.** A `.venv` in the project folder (Python 3.14), with packages listed in `requirements.txt`. Data Wrangler in VS Code shows the CSVs as tables. Every Claude Code prompt runs Python through `.venv/bin/python`.
- [x] Run `ee.Authenticate()` once, then check that `ee.Initialize(project="your-project-id")` works.

  **Done.** Earth Engine initializes from Python with your project ID.
- [x] Add `data/` to `.gitignore`. Raw exports stay out of the repo; scripts rebuild them.

  **Done.** `data/` is in `.gitignore`, so the CAL FIRE download, MTBS outlines and interim files stay on your Mac.
- [x] Shortlist fires: filter the MTBS boundaries to wildfires that started in 2017 to 2020 inside California, sort by acres, and note each fire's main vegetation type. Save 15 to 20 picks to `extract/fires.csv` with their MTBS `Event_ID`.

  **Done.** 18 fires are in `extract/fires.csv`: THOMAS, ALAMO, HOLY, RANCH, COUNTY, BOBCAT, LAKE, APPLE, EL DORADO, CARR, FERGUSON, DONNELL, HIRZ, DELTA, CREEK, CASTLE, NORTH COMPLEX and RED SALMON COMPLEX. `check_veg_types.py` measured land cover on the 2016 map: 10 forest, 8 shrubland, none over 10% developed (CARR is highest at 4.9%). The query script is now `extract/list_recent_candidates.py`, renamed Nov 6 (commit e738d22). All 18 have fire\_group set to recent (commit c916136).

**Added for full recovery:**

- [x] Build the older candidate pool with `extract/build_older_candidates.py`: California wildfires that started in 2000 to 2010, the 150 largest by acres. The script removes 3 by a named list, each with its reason: MINE/OTAY (part of its outline is in Mexico), and LICK and LOCKHEED (no pixels in their severity mosaic). The other 147 go to `extract/candidates_older.csv`.

  **Done (Oct 29).** The first version kept 60 candidates. It was widened to 150 because only 3 forest candidates had 25% reburn or less. After the 3 exclusions, 147 remain. Backups of the earlier files (`*_v1`, `fires_backup_before_v2.csv`) stay on your Mac, uncommitted.
- [x] For each candidate, measure land-cover shares on the 2001 map instead of 2016, since 2016 is after these fires, and set `veg_group` with the same 50% forest rule. For fires in 2000 and 2001, even the 2001 map may already show the burn.

  **Done.** `build_older_candidates.py` measures the 2001 shares for the candidates. `check_veg_types.py` was also updated to choose the map by `fire_group`: 2016 for recent fires, 2001 for older ones.
- [x] For each candidate and each of the 18 recent fires, measure the hectares in severity classes 1 to 4 (`ha_sev1` to `ha_sev4`) from its ignition year's mosaic.

  **Done.** Two problems surfaced here, and you chose to drop all three fires: MINE/OTAY's severity covers its Mexican part while its acres don't, and LICK and LOCKHEED have no severity pixels.
- [x] Measure reburns for all 165 fires, in California Albers (EPSG:3310). `reburn_share_full` is the share of a fire that burned again, through the latest data; use it for screening. `reburn_share_6yr` counts only the 6 years after ignition, so recent and older fires compare over the same window.

  **Done.** Among the recent fires, COUNTY (2018) stands out: 75.4% reburned in full and 75.3% within 6 years. Adding prescribed burns raised 43 candidates' reburn; only UNNAMED (2005) crossed the 50% flag.
- [x] A later fire is any MTBS perimeter of any fire type (except the fire's own Event\_ID), plus CAL FIRE's fire perimeters (`firep25_1`) and prescribed burns (`rxburn25_1`). CAL FIRE adds small fires and the 2024 and 2025 seasons, which MTBS lacks. A perimeter counts only if it started more than 30 days after ignition, which keeps a fire's own CAL FIRE record out. An undated CAL FIRE record counts only if its year is after the ignition year. Invalid shapes are repaired with `make_valid` first.

  **Done.** CAL FIRE's site blocked automated downloads, so you supplied the link to `fire251gdb.zip`. 699 invalid shapes were repaired (406 fire perimeters, 293 prescribed burns). Your choices: the 30-day rule applies to MTBS and CAL FIRE alike, and prescribed burns count. 7,157 CAL FIRE records have no start date; 21 prescribed burns have no year either, so they never count. MTBS outlines are saved in `data/external/mtbs_needed.gpkg`.
- [x] Flag candidates, never filter them: developed land over 10%, high severity under 100 ha, full reburn over 50%, and ignition in 2000 or 2001. Currently 25 forest and 52 shrubland candidates have neither the reburn nor the high-severity flag.

  **Done (Nov 6).** The 77-fire shortlist is saved in `data/interim/shortlist_older.csv`.
- [x] Pick about 18 older fires from the candidates, mixing shrubland and forest (decision for you). Add them to `extract/fires.csv` with `fire_group` set to `older`, copying their columns from `extract/candidates_older.csv`. The 2017 to 2020 fires stay `recent`.

  **Done (Nov 6).** Claude picked these at your request, and they're now in `extract/fires.csv`: 36 fires, 18 recent and 18 older. All 9 older forest fires are labeled conifer and all 9 shrubland fires chaparral; none sits near a label cutoff. Screens: forest or shrub at least 60% of the area, no developed or land-cover flag, 6-year reburn at most 10%, chaparral-type shrubland, and one fire per cluster spread across years and regions.

  Forest (9): HONEYDEW, POWER, CUB COMPLEX (CUB), CORRAL, AMERICAN RIVER COMPLEX (GOVERNMENT), LIME COMPLEX (LIME), HAT CREEK COMPLEX (SUGARLOAF), KNIGHT, SHEEP COMPLEX.

  Shrubland (9): WILLIAMS, COYOTE, PINE, MILLARD, RICO, WITCH, WALKER, LA BREA, BULL.
- [x] Choose the reburn rule (decision for you): drop heavily reburned fires, drop reburned points, or stop tracking a point at its reburn year. Day 1 records each point's reburn year, so any of these can be applied on Day 3.

  **Decided (Nov 6): stop tracking a point at its reburn year (censor it).** Chosen for the least bias and variance: it keeps every clean year before a reburn and drops only readings the second fire changed. Points reburned before year 3 have no year-3 value, so they leave the year-3 regression and model. In Kaplan–Meier, a reburned point counts as not yet recovered up to its reburn year.

  On Day 4, test the assumption behind it, that reburning isn't tied to recovery speed: compare years 1 and 2 of points that later reburned with points that didn't. Also rerun the main results with reburned points dropped entirely, and report both.

## Day 1: sample points in Earth Engine (about 5½ hours)

Goal: about 2,000 sample points per fire (1,000 burned, 1,000 control), each with severity and terrain, saved as a CSV.

- [ ] Write `extract/sample_points.py`. Load your fires from the MTBS boundaries by `Event_ID`, and export a fire table: ID, name, ignition date, acres, and centroid.

  **Started.** The first step is written: it loads the fires by Event\_ID and saves the fire table to `data/raw/fires_table.csv`, now including `fire_group`. It has only run on the 18 recent fires, and the older fires are now in fires.csv, so it's ready to rerun. The sampling steps aren't written yet.
- [ ] Before sampling, remove any part of each fire's perimeter that burned in the 10 years before its ignition, using the combined MTBS and CAL FIRE perimeters, so every baseline is steady (decided Nov 6). Record the share of each fire removed, and store each point's most recent earlier fire year.
- [ ] For each fire, take that year's CONUS severity mosaic (filter by date and `study_area`). Draw a stratified sample of 250 points per severity class 1 to 4 inside the perimeter with `stratifiedSample`, using a fixed seed. Skip classes 0, 5 and 6. Give each burned point an area weight: its class's hectares inside the remaining perimeter (after the prior-fire removal) divided by the points sampled in that class.
- [ ] Draw 1,000 control points in a ring 1 to 5 km outside the perimeter, after removing any area that burned in another fire in the 10 years before ignition, using the same MTBS and CAL FIRE perimeters as the Day 0 reburn check. After the fire, a control that burns stays in the control trend until its burn year, then drops out; record that year like a reburn year (decided Nov 6).
- [ ] Give every point, burned and control, a reburn year: the first year a later fire in the combined MTBS and CAL FIRE perimeters covers it, or blank if none. Your Day 0 reburn rule decides how it is used.
- [ ] Management (decided Nov 7; the project studies recovery on its own): record each point's first post-fire management year from the Forest Service FACTS database: planting, seeding, salvage logging, site preparation or herbicide treatment. Burned points are censored from that year, like reburns. A control inside a recorded harvest drops out of the control trend from that year. In forest fires, drop points on private land (outside CAL FIRE's public ownership layer): it has no management records, and timberland must be restocked after harvest under state law.
- [ ] Record whether each point lies in a national park or wilderness area (PAD-US), for the robustness check on land where no one chooses what to plant or log.
- [ ] Check that no two fires' burned areas or control rings overlap, and report any that do.
- [ ] Add each point's NLCD land-cover class (2016 map for recent fires, 2001 for older) and elevation, slope and aspect from SRTM with `sampleRegions`.
- [ ] Export with `ee.batch.Export.table.toDrive`. Exports run as background tasks, so check `task.status()`, then download to `data/raw/`.
- [ ] In Python, compute each burned point's distance to the fire's edge with geopandas in California Albers (EPSG:3310). Unburned edges are where seeds blow in from, so this is a strong feature later.
- [ ] Map one fire's points over its perimeter to check them by eye. geemap layers the perimeter, the severity map and your points on one interactive map in a notebook.

Done when: `data/raw/points.csv` has roughly 2,000 rows per fire, and the map shows control points outside the perimeter and burned points inside.

## Day 2: greenness per year, plus weather (about 6½ hours)

Goal: one NDVI and NBR value per point per summer, from 6 summers before each fire (as early as 1996) through 2026, a weather table per fire, and everything loaded raw into DuckDB.

- [ ] Write `extract/ndvi_annual.py`. Merge the Landsat 5, 7, 8 and 9 collections (from 2013 on, leave out Landsat 7 except for the overlap check, avoiding its stripe gaps and later orbit drift; decided Nov 7) and keep scenes from June 1 to August 31 over your fires only, to save compute.
- [ ] Per scene: scale the reflectance bands (multiply by 0.0000275, then add −0.2), and mask pixels flagged in `QA_PIXEL` bits 1 to 4 (dilated cloud, cirrus, cloud, cloud shadow). Then adjust Landsat 5 and 7 reflectance to match Landsat 8 with the published cross-sensor coefficients (Roy et al. 2016, in Sources) before computing any index. The coefficients were fit on Landsat 7 vs. 8, so check the match where sensors overlap: Landsat 5 vs. 7 (1999 to 2011) and Landsat 7 vs. 8 (2013 onward). Median compositing fills most of the Landsat 7 stripe gaps after 2003. Google's harmonization tutorial says its procedure is "not recommended or necessary" for Collection 2 surface reflectance, so let the overlap check decide whether to apply the adjustment at all. Decided Nov 7: measure the overlap gap separately for burned and unburned surfaces, and adjust only if it is bigger than the controls' normal year-to-year noise. Flag summer 2012, which has only Landsat 7 (Landsat 5 ended in late 2011 and Landsat 8 began in 2013), and check results without it. The eemont package's .preprocess() can do the cloud masking and scaling for Landsat 4 to 9 Collection 2, and .spectralIndices() computes indices by name; check its masking against the QA bits above, and that NBR is in its index list.
- [ ] Compute NDVI from `SR_B5` (near infrared) and `SR_B4` (red), and NBR from `SR_B5` and `SR_B7` (shortwave infrared). On Landsat 5 and 7 the band numbers differ: near infrared is SR\_B4, red is SR\_B3, and shortwave infrared is SR\_B7.
- [ ] Take the median per summer, plus a count of clear scenes, and sample it at every point. Export one table per year with point ID, year, NDVI, NBR and clear-scene count.
- [ ] Write `extract/weather.py`. For each fire's centroid, call the Open-Meteo historical API for daily rain and mean temperature from October 1990 to September 2026, one call per fire. Save the raw responses.
- [ ] Write `extract/load_raw.py`, which loads every raw file into DuckDB as `raw_*` tables with `read_csv_auto`, untouched. Later steps never edit raw data.
- [ ] Spot-check: plot one high-severity point's NBR and NDVI by year. It should drop sharply the summer after the fire.

Done when: the raw tables hold every fire, point, point-year and weather day, and one rebuild script recreates them from the exports.

## Day 3: the SQL warehouse (about 4½ hours)

Goal: raw tables become clean, tested analysis tables in three SQL layers, rebuilt by one command.

- [ ] Staging, one model per raw table in `sql/staging/`: cast types, turn the MTBS ignition date (milliseconds since 1970) into a date, label severity classes, and add northness as the cosine of aspect.
- [ ] Define post-fire year 1 as the first summer that starts after ignition. Drop summer composites that straddle the ignition date, and keep the 3 summers before it as the baseline, plus the 3 summers before those for the pre-trend test (Day 4).
- [ ] Intermediate models: each point's pre-fire baseline, each fire's control trend by year, estimated as defined in The question and the data (weighted, with control-point and year fixed effects; control-years with NBR at or below 0 can't be logged, so drop and count them), and weather by water year (October to September), with rain as a percent of the 1991 to 2020 average. Also compute the recovery index for the control points and take its weighted 10th percentile for each fire: that's each fire's raw threshold. Then partially pool the thresholds toward the pooled value (see "Partial pooling" in The question and the data), and fix them before any Day 4 analysis. Before fixing them, check whether control RI spreads out as years pass; if it does, set the thresholds by years since fire.
- [ ] Drop points, both burned and control, with a mean NDVI below 0.2 (rock, roads, bare ground) or a mean NBR below 0.1 over all 6 pre-fire summers (the 6-summer mean limits regression to the mean from screening on noisy values), where the NBR recovery ratio becomes unstable because it divides by a number near zero or below it. A point that fails either screen is dropped from both the NBR and NDVI analyses, so the two compare the same points. Controls are screened too because they set the recovery thresholds. Check the pre-fire NBR distribution first: 0.1 is a judgment value, and sparse shrubland loses the most points, so report drops per fire and per vegetation group. Decided Nov 7: keep 0.1, rerun the main results at 0.05 and 0.15, and add a robust (Huber) regression check, since ratios with small baselines have heavy tails. Also drop summers with fewer than 3 clear scenes. Decided Nov 7: no gap filling. The 2-summer recovery rule skips gap summers and uses the next clear one, and a recovery whose timing spans a gap is recorded as interval-censored. Many gaps come from smoke, and smoky years are dry, high-fire years when recovery may stall, so the gaps aren't random: report the gap share by year, fire and fire group. Count every drop for the quality report. Apply your reburn rule from Day 0 here as well.
- [ ] Robustness check only (decided Nov 7): flag disturbances neither perimeter set maps. After year 2, flag a point when its recovery index drops by at least 0.2 in one summer and stays down the next, while its fire's control trend moves less than 0.05. Rerun the main results treating flagged points as censored from that year, with controls flagged the same way. It stays out of the main analysis because what remains after mapped fires and management is mostly drought dieback, beetles and delayed tree death, which are part of real recovery.
- [ ] Marts in `sql/marts/`: `mart_point_year` with two recovery indexes per point per year, NBR (main) and NDVI (robustness check); `mart_point_recovery` with one row per burned point (RI at years 1, 3 and 5, years to recovery, a still-not-recovered flag, its area weight, and model features); `mart_fire_summary` for the dashboard.
- [ ] Use window functions where they fit: `LAG` for year-over-year change, and the first year a point reaches the recovery threshold and stays at or above it the next observed summer (LEAD over observed summers skips gaps).
- [ ] Write tests in `sql/tests/`, each a query that returns rows only when something is wrong: unique point-year keys, NDVI between −1 and 1, every point linked to a fire, 3 baseline summers per fire, and no control point inside any perimeter.
- [ ] Write `run_sql.py` to run the models in order, then the tests, failing loudly on any test that returns rows.
- [ ] Write `docs/data_quality.md`: rows at each layer, what was dropped and why, the share of each fire removed by the 10-year prior-fire rule, control counts per fire and per fire group, and the share of points censored by management or dropped as private land.

Done when: one command rebuilds the warehouse from raw and every test passes. Stretch: port the models to dbt with the DuckDB adapter, which analytics engineering roles look for.

## Day 4: recovery analysis (about 4½ hours)

Goal: 3 to 5 findings, each with a number and a chart, from methods that hold up to scrutiny.

- [ ] Pre-trend test, first: compute RI for summers 4 to 6 before each fire against the usual 3-summer baseline. For burned points it should stay flat near 1 before the fire, the standard check of parallel trends in a difference-in-differences design. Plot it by fire group, vegetation group and severity, since drought-stressed or beetle-killed stands may be both likelier to burn severely and already declining. Decided Nov 7: whatever it shows, report the pre-trends with confidence intervals and Rambachan–Roth sensitivity bounds over a range of allowed violations, and never drop fires based on the test, because filtering on a pre-test distorts inference (Roth 2022).
- [ ] Inference rules (decided Nov 7): bootstrap the whole pipeline by fire, re-estimating control trends, thresholds and labels in every draw, so their uncertainty carries into every interval. Fix the main hypotheses before seeing results, and apply a Holm adjustment within that family. Report confidence intervals and the smallest effect stage 2 could detect with 36 fires. Treat severity effects as associations, not causes: severity follows fuel, weather and terrain, which also shape recovery.
- [ ] Recovery curves: median recovery index by years since fire, one line per severity class. Build confidence bands by resampling whole fires, not points. Points in the same fire aren't independent, and saying so earns credibility.
- [ ] Control comparison: for one fire, plot raw NDVI for burned and control points by calendar year. It's the same logic as an A/B test with a pre-period, and it shows why dry years don't fool your measure.
- [ ] Regression, in two stages. Stage 1, within fires: explain RI at year 3 with severity, slope, northness, elevation, distance to edge and baseline NDVI, plus a fixed effect for each fire, which removes any fire-level error in the control trend from these effects. Fit it with statsmodels, and get p-values from a wild cluster bootstrap by fire using the wildboottest package; it treats each fire as a group and stays reliable with few fires, where regular clustered standard errors are too optimistic. Stage 2, between fires: regress each fire's estimated fixed effect from stage 1 on rain in the first 2 years, forest vs. shrubland and older vs. recent, with the 36 fires as observations and robust (HC3) standard errors. Also run stage 2 weighted by each fire effect's precision (1 ÷ its squared standard error), and report both. As a check on stage 1, rerun it with log RI (points with RI above 0), where fire fixed effects remove the control-trend error exactly rather than approximately. Write one plain sentence per coefficient that matters. As a robustness check, also compute Conley standard errors, which allow points close together on the map to be correlated, including across fire boundaries. Decided Nov 7: use a Bartlett kernel, which can't give a negative variance, and three cutoffs from the residual correlogram (half, one and two times the distance where correlation fades, by vegetation group), and report whether conclusions change. They're robustness only; the wild cluster bootstrap is the main inference. With about 36,000 points, use a neighbor search limited to the cutoff. pyfixest doesn't list Conley errors, so use R's fixest package or code them by hand in Python.
- [ ] Time to recovery: interval-censored Kaplan–Meier curves by severity with lifelines, weighted for censoring (next item), treating points not yet recovered by 2026, or reburned or managed first, as censored, with confidence bands from resampling whole fires. Instead of a log-rank test, which treats points as independent, fit a discrete-time hazard model: a complementary log-log regression on point-years at risk, which handles uneven intervals across gap summers, with a dummy for each year since fire as the baseline hazard, plus severity, vegetation group and fire group, and standard errors clustered by fire. This is the same survival analysis used for customer retention and churn. The older fires give 16 to 24 summers, long enough to see full recovery or its absence: report time to full recovery by severity and by forest vs. shrubland, and the share of points still not recovered by 2026. Anything pooled across severity classes, such as forest vs. shrubland curves and that share, uses area weights.
- [ ] Management censoring (decided Nov 7): managers replant and salvage-log where natural recovery looks worst, so censoring treated points biases results toward faster recovery. Correct it with inverse-probability-of-censoring weights from a yearly censoring model (severity, distance to edge, slope, ownership, vegetation and the point's recovery so far), one model covering both reburn and management. Report the share censored by management, by severity and fire, and compare years 1 and 2 of later-treated vs. never-treated points. Repeat the main results on national park and wilderness land only, where no one chose what to treat. Add a tipping-point analysis: how much worse treated points would have had to recover to overturn the main conclusions.
- [ ] Required robustness check: repeat the recovery curves, the regression and the time-to-recovery analysis with the NDVI recovery index. Report results for both indices, and note where they disagree, especially in conifer fires. Also, following Martín-Ortiz et al. (2026), rerun time to recovery using each point's own pre-fire baseline without the control adjustment, and report whether recovery times change. Rerun the main results with controls only 2 to 5 km out, to check for spillover from fire lines and salvage logging. For the reburn rule, compare years 1 and 2 of points that later reburned with points that didn't, and rerun the main results with reburned points dropped entirely. Cross-check (decided Nov 7): measure recovery with LandTrendr, built into Earth Engine as ee.Algorithms.TemporalSegmentation.LandTrendr, on 2 or 3 fires chosen at random in advance, and compare fire rankings rather than levels; NBR stays the main measure. Comparing with the spectral-recovery Python package is optional.
- [ ] Save charts to `docs/figures/` and write `docs/findings.md`, one short paragraph per finding.

Done when: each finding states a number, the chart behind it, and its caveat.

## Day 5: the recovery model (about 4½ hours)

Goal: a model that flags slow-recovery areas right after a fire, honestly tested on fires it never saw.

**Originally for professor review; decided Nov 7 in the items below:**

- **Which models to compare.** Currently severity-only logistic regression, full logistic regression and gradient boosting; random forest isn't included.
- **How models are judged.** Currently ROC AUC plus a budget score: of all the slow areas, what share the model's top 20% of picks catch, compared with severity alone. The 20% is an assumed crew budget. From the course lab: consider the one-standard-error rule, preferring the simpler model when its score is within one standard error of the best.
- **How many folds for testing on held-out fires.** Folds are grouped by fire, but the number isn't set yet. Options: 10 grouped folds (the lab's default) or leave-one-fire-out (36 folds of one fire each).

* [ ] Target: "slow" uses the year-15-predictive cutoff at year 3 (see The question and the data). As the required robustness check, rerun the model comparison with an NDVI-defined target. The use case is a land manager choosing where to replant within about a year of a fire: MTBS forest severity comes from imagery taken the next growing season, and replanting usually happens 1 to 3 years after a fire anyway.
* [ ] Features: use only what's known at that moment, namely severity, terrain, distance to edge, baseline NDVI and fire size. Rain in years 1 and 2 isn't known yet, so train a second version with it and report the difference separately.
* [ ] Validate with stratified grouped folds (decided Nov 7: `StratifiedGroupKFold`, 6 folds × 5 repeats, balanced across fire group and vegetation group), so each test fold holds whole fires. Add two checks: leave one region out, and train on older fires then test on recent ones. Also run plain random K-fold and report the gap: nearby points leak information, and showing that you caught it is a strong interview story. Use one fixed, seeded fold assignment per repeat so every model is tested on the same fires. Tune any settings, such as gradient boosting's, inside each fold's training fires only, never on its test fires. Report each fold's score as well as the average, and check how stable the ranking of models is across the repeats. List each fire's held-out score: if one fire dominates, investigate it (bad controls, a reburn, development), and exclude it only for a documented reason outside the model, reporting results with and without it. A model that scores better on held-out fires than on its training fires is a warning sign, not good news.
* [ ] Compare 4 models (decided Nov 7): severity only (the rule of thumb managers already use), logistic regression on all features, an L2-penalized logistic regression, and `HistGradientBoostingClassifier`. Use nested grouped cross-validation: tune inside each fold's training fires, with inner folds also grouped by fire. Severity and RI both come from NBR, so part of their link is built in; treat severity as a predictor, not a cause.
* [ ] Main score (decided Nov 7): within-fire, area-weighted budget recall. If crews can treat 20% of a fire's burned area, what share of its slow area do the model's top picks catch, compared with severity alone? Average it over fires, and show the curve from 10% to 40%. Also report within-fire and pooled ROC AUC and the Brier score, all area-weighted, and compare models with the corrected resampled t-test (Nadeau & Bengio 2003).
* [ ] Check calibration overall and fire by fire, to catch fire-level label shifts, then explain the model with permutation importance and partial dependence plots for distance to edge and severity.
* [ ] Map predicted risk against actual slow areas for one held-out fire. lonboard can map all points at once in a notebook.
* [ ] Write `docs/model_card.md`: training data, intended use, metrics on held-out fires, and known limits.

Done when: you can say in one sentence how much more slow-recovery area the model catches than severity alone, on fires it never saw.

## Day 6: dashboard and field-data design (about 4½ hours)

Goal: a public dashboard for two audiences, plus the piece only a Faster Forests applicant would build.

**Tableau Public dashboard (about 2½ hours)**

- [ ] Export the marts and model predictions to CSV. Tableau Public reads files, not DuckDB, and everything you publish there is public, which suits public data.
- [ ] Research view: recovery curves by severity with a fire filter, a fire-comparison chart, and a map of points colored by RI at year 3 or by predicted risk.
- [ ] Summary view: 3 big numbers, one chart, and two plain sentences for a customer or funder.
- [ ] Publish and put the link in the README.

**Field-data design for Faster Forests (about 2 hours)**

- [ ] Write `field/schema.sql` with `site`, `plot`, `planting` and `field_check` tables. Each plot stores its fire and coordinates, so field results join to the satellite record for the same spot.
- [ ] Build `field/field_check.xlsx` as an XLSForm: scanned plot ID (barcode field), GPS point, date, species planted, plants alive, height in cm, browse damage (pick one), photo and notes. Add a constraint so plants alive can't exceed plants planted.
- [ ] XLSForms run offline in KoboCollect and ODK Collect. Kobo's free Community plan covers nonprofits and educational institutions, with 5,000 submissions a month, so test it through your school if eligible.
- [ ] Write `field/README.md`: how a crew's checks flow into the same warehouse, and how the risk map tells them where to put plots first.

Done when: the dashboard has a public link, and the form loads on a phone and enforces its constraint.

## Day 7: write-up and demo (about 4 hours)

Goal: a repo a reviewer understands in 2 minutes, and a write-up you can send to any hiring manager.

- [ ] Write the README: the question in one line, the top 3 findings with numbers, a dashboard screenshot, the architecture diagram (GitHub renders Mermaid), how to rebuild everything, and limitations (neither NBR nor NDVI measures tree cover, MTBS maps only large fires (CAL FIRE perimeters fill some gaps in the reburn checks but are incomplete too), controls aren't perfect twins, older fires rely on Landsat 5 and 7 data adjusted to match Landsat 8, results exclude land that burned in the 10 years before a fire (where forest most often turns into shrub), the older vs. recent comparison is confounded with sensor era and climate period, and results describe untreated land (planted or salvage-logged points are censored, private land in forest fires is dropped, and post-fire seeding is only recorded on national forests)).
- [ ] Write `docs/platform_comparison.md`: one table comparing KoboToolbox, ODK, AppSheet, Airtable and ArcGIS Survey123 on cost, offline use, photo and GPS support, ease for field crews, and data export, with a recommendation for Faster Forests.
- [ ] Publish a short write-up on your blog or LinkedIn: the question, 3 charts, what you'd do next.
- [ ] Record a 2-minute demo: one command rebuilds the warehouse, tests pass, the model's held-out results, the dashboard, and the field form on a phone.
- [ ] Add your resume bullets (see How to pitch it), and pin the repo on your GitHub profile.

Done when: the repo, dashboard and video links are ready to paste into an application.

## Warehouse schema

Four core tables hold everything the marts are built from; each row traces to a fire, a point and a summer. This is DuckDB SQL for the staging layer's output.

```sql
create table fire (
  fire_id       varchar primary key,      -- MTBS Event_ID
  fire_name     varchar not null,
  ignition_date date    not null,
  acres         double  not null,
  centroid_lat  double  not null,
  centroid_lon  double  not null,
  veg_type      varchar check (veg_type in ('chaparral', 'conifer', 'woodland', 'grassland', 'mixed'))
);

create table sample_point (
  point_id       varchar primary key,
  fire_id        varchar not null references fire (fire_id),
  is_control     boolean not null,
  severity_class smallint check (severity_class between 1 and 4),  -- null for controls
  latitude       double  not null,
  longitude      double  not null,
  elevation_m    double,
  slope_deg      double,
  aspect_deg     double,
  northness      double,                  -- cos(aspect): 1 = north-facing
  dist_to_edge_m double                   -- burned points only
);

create table point_summer (
  point_id     varchar  not null references sample_point (point_id),
  summer_year  smallint not null,
  ndvi         double check (ndvi between -1 and 1),
  nbr          double check (nbr between -1 and 1),
  clear_scenes smallint not null,
  primary key (point_id, summer_year)
);

create table fire_water_year (
  fire_id         varchar  not null references fire (fire_id),
  water_year      smallint not null,      -- Oct 1 to Sep 30, named by its ending year
  rain_mm         double   not null,
  rain_pct_normal double,                 -- vs the 1991 to 2020 average
  mean_temp_c     double,
  primary key (fire_id, water_year)
);
```

Two mart queries show the window-function work recruiters look for:

```sql
-- Year-over-year change in recovery for each point
select point_id, years_since_fire, ri_nbr,
       ri_nbr - lag(ri_nbr) over (partition by point_id order by years_since_fire) as ri_change
from mart_point_year;

-- First year each burned point reached recovery and stayed there the next summer;
-- null means not yet (censored). rec_threshold = this fire's partially pooled threshold, joined on fire_id.
with flagged as (
  select point_id, years_since_fire,
         ri_nbr >= rec_threshold
           and lead(ri_nbr) over (partition by point_id order by years_since_fire) >= rec_threshold
           as recovered_2yr
  from mart_point_year
  where not is_control
)
select point_id,
       min(years_since_fire) filter (where recovered_2yr)          as years_to_recovery,
       max(years_since_fire)                                       as years_observed,
       min(years_since_fire) filter (where recovered_2yr) is null  as not_yet_recovered
from flagged
group by point_id;
```

## Data dictionary

Start `docs/data_dictionary.md` from this table; the last four rows are computed in the marts, never stored raw.

| Field | Table | Type | Units or allowed values | Source |
| --- | --- | --- | --- | --- |
| `fire_id` | fire | text | MTBS Event\_ID | MTBS boundaries |
| `ignition_date` | fire | date | YYYY-MM-DD, from milliseconds since 1970 | MTBS boundaries |
| `acres` | fire | decimal | Acres inside the burn boundary | MTBS boundaries |
| `veg_type` | fire | text | chaparral, conifer, woodland, grassland, mixed | Your label |
| `fire_group` | fire | text | recent (ignited 2017 to 2020) or older (ignited 2000 to 2010) | Your label |
| `is_control` | sample\_point | boolean | True if outside the perimeter, 1 to 5 km out | Sampling script |
| `severity_class` | sample\_point | integer | 1 unburned to low, 2 low, 3 moderate, 4 high; empty for controls | MTBS severity mosaic |
| `elevation_m` | sample\_point | decimal | Meters | SRTM |
| `slope_deg` | sample\_point | decimal | Degrees, 0 to 90 | SRTM, via `ee.Terrain.products` |
| `northness` | sample\_point | decimal | −1 (south-facing) to 1 (north-facing) | Computed from aspect |
| `dist_to_edge_m` | sample\_point | decimal | Meters to the nearest perimeter edge | geopandas, EPSG:3310 |
| `summer_year` | point\_summer | integer | Calendar year of the June 1 to August 31 composite | Landsat 5 to 9 |
| `ndvi`, `nbr` | point\_summer | decimal | −1 to 1, median of clear scenes | Landsat 5 to 9 |
| `clear_scenes` | point\_summer | integer | Cloud-free scenes in the composite; under 3 is dropped | Landsat 5 to 9 |
| `rain_mm` | fire\_water\_year | decimal | Millimeters, October 1 to September 30 | Open-Meteo |
| `rain_pct_normal` | fire\_water\_year | decimal | Percent of the 1991 to 2020 average | Computed |
| `years_since_fire` | mart\_point\_year | integer | 1 = first full summer after ignition | Computed |
| `ri_nbr`, `ri_ndvi` | mart\_point\_year | decimal | Recovery index from NBR (main outcome) and from NDVI (robustness check); 1 = back to pre-fire level, relative to controls | Computed |
| `years_to_recovery` | mart\_point\_recovery | integer | First year RI reaches the control-based threshold (its fire's partially pooled 10th percentile of control RI) and stays there the next summer; empty if not yet | Computed |
| `slow_risk` | predictions | decimal | Model probability of slow recovery, 0 to 1 | Day 5 model |

## How to pitch it

One project, five framings: lead with the part each role screens for, and link straight to it.

| Role | Lead with | Link to |
| --- | --- | --- |
| Faster Forests | Field-data design, the replanting risk map, the platform comparison | `field/README.md`, dashboard |
| Data or business analyst | SQL marts, the Tableau dashboard, the plain-language summary | Dashboard, `sql/` |
| Product analyst | Control comparison (A/B logic) and time to recovery (retention logic) | `docs/findings.md` |
| Data scientist | Leave-fires-out validation, the leakage gap, the model card | `docs/model_card.md` |
| Analytics engineer | Layered SQL with tests and a one-command rebuild | `sql/`, `run_sql.py` |

Resume bullets to fill in with your real results:

- Built a Python and SQL pipeline (Earth Engine, DuckDB) over federal wildfire records and Landsat imagery, producing \[N\] tested point-year rows across \[N\] California fires.
- Measured post-fire vegetation recovery against unburned controls with survival analysis and regression with wild cluster bootstrap inference; found \[your top finding with its number\].
- Trained a gradient-boosting model validated on held-out fires that caught \[X\]% of slow-recovery area in its top 20% of picks, versus \[Y\]% for burn severity alone; published a Tableau Public dashboard.

## Risks and fallbacks

The satellite extraction on Days 1 and 2 is the riskiest part; everything after runs on your laptop.

| Risk | Fallback |
| --- | --- |
| Earth Engine registration is slow | Pull the same Landsat data from Microsoft Planetary Computer's free STAC catalog (`landsat-c2-l2`) with `pystac-client` and `planetary_computer.sign_inplace`, no account needed. Get MTBS perimeters from the [data.gov download](https://catalog.data.gov/dataset/monitoring-trends-in-burn-severity-burned-areas-boundaries-for-1984-2022). |
| Exports run long | Cut to 10 fires and 150 points per severity class. The analysis works the same with fewer points. |
| Smoke or cloud leaves gaps | Keep the clear-scene count, drop summers under 3, and report how many point-years that removed. |
| Recovery doesn't differ much by severity | That's a finding, not a failure. Check the NDVI results and conifer fires separately before concluding. |
| Random-split scores look too good | Expected: nearby points leak. Report the grouped-by-fire score as the real one. |
| Tableau takes longer than planned | Ship the Research view only, and make the plain-language summary a page in the README. |

If you fall behind, cut in this order:

1. The dbt port
2. The blog post (keep the README)
3. Testing the form on a phone (keep the XLSForm and schema)

Never cut the control-adjusted recovery index, the NDVI robustness check, the SQL tests, the leave-fires-out validation, or the README's limitations section.

## Sources

- [Earth Engine catalog: MTBS Burned Area Boundaries](https://developers.google.com/earth-engine/datasets/catalog/USFS_GTAC_MTBS_burned_area_boundaries_v1) (1984 to 2024, attributes, free use)
- [Earth Engine catalog: MTBS Burn Severity Mosaics](https://developers.google.com/earth-engine/datasets/catalog/USFS_GTAC_MTBS_annual_burn_severity_mosaics_v1) (asset ID, Severity band, class values, 30 m)
- [Earth Engine noncommercial tiers](https://developers.google.com/earth-engine/guides/noncommercial_tiers?authuser=0) (Community tier, 150 compute-hours a month)
- [USGS: Landsat Collection 2 Level-2 scale factors](https://usgs.gov/faqs/how-do-i-use-scale-factor-landsat-level-2-science-products) (multiply by 0.0000275, add −0.2)
- [Open-Meteo](https://open-meteo.com/) (free non-commercial API, no key, historical data back to 1940)
- [KoboToolbox pricing](https://kobotoolbox.org/pricing) (free Community plan for nonprofits and educational institutions, 5,000 submissions a month)
- [KoboToolbox: account usage limits](https://support.kobotoolbox.org/account_usage_limits.html) (XLSForm support, offline collection)
- [Planetary Computer case study](https://cng-python.gishub.org/book/case-studies/planetary-computer) (anonymous access, `landsat-c2-l2`, asset signing)
- [data.gov: MTBS burned area boundaries](https://catalog.data.gov/dataset/monitoring-trends-in-burn-severity-burned-areas-boundaries-for-1984-2022) (download outside Earth Engine)
- [CAL FIRE: fire perimeters](https://www.fire.ca.gov/what-we-do/fire-resource-assessment-program/fire-perimeters) (firep25\_1 and rxburn25\_1, April 2026 release, File Geodatabase download; the data set is incomplete, per CAL FIRE)
- [Activity FACTS Common Attributes](https://catalog-beta.data.gov/dataset/activity-facts-common-attributes-feature-layer) (Forest Service management activities, updated weekly)
- [California Land Ownership](https://catalog.data.gov/dataset/california-land-ownership-78e36) (CAL FIRE FRAP; public land only, so private land is what it leaves out)
- [PAD-US data download](https://www.usgs.gov/programs/gap-analysis-project/science/pad-us-data-download) (protected areas, including parks and wilderness)

* Roy et al. (2016), [Characterization of Landsat-7 to Landsat-8 reflective wavelength and normalized difference vegetation index continuity](https://openprairie.sdstate.edu/gsce_pubs/34), *Remote Sensing of Environment* 185: 57–70 (cross-sensor adjustment coefficients)

- Martín-Ortiz, Iranzo, Borini Alves, Montorio & Pérez-Cabello (2026), [Effect of baseline definition on post-fire resilience metrics derived from Landsat time series in *Pinus halepensis*](https://www.mdpi.com/2072-4292/18/9/1352), *Remote Sensing* 18(9): 1352 (control-based recovery threshold, persistence rule, reference comparison)

* Tools: [eemont](https://pypi.org/project/eemont) (Earth Engine preprocessing and spectral indices), [geemap](https://pypi.org/project/geemap) (interactive Earth Engine maps), [lonboard](https://developmentseed.org/lonboard/latest/) (fast notebook maps of many points), [LT-GEE](https://www.github.com/eMapR/LT-GEE) (LandTrendr), [spectral-recovery](https://github.com/PEOPLE-ER/Spectral-Recovery/) (recovery metrics)
* [Google Earth Engine: Landsat ETM+ to OLI harmonization tutorial](https://developers.google.com/earth-engine/tutorials/community/landsat-etm-to-oli-harmonization) (Roy et al. coefficients in code; notes it isn't needed for Collection 2)

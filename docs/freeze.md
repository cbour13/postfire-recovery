# The pipeline frozen for the external test

Frozen on branch `sensor-harmonization`, before any external fire was drawn.
- **The code.** Commit `925bf26`: the entry point, `4c9abf4`, plus one fix found by the first dry run (below). The final dry run ran on it with a clean tree.
- **The tagged commit.** `frozen-for-external-test` adds only this file and the log entry in `docs/deviations.md`.
- **No method changed.** The 36-fire build rebuilt from this code is identical to the main warehouse in all 34 tables, and the 36 fires' sampling areas rebuilt from it are identical to the stored file in all five layers.

My decisions, made before the entry point was built:
- the block size is frozen at 3,000 m;
- censoring weights come from the frozen 36-fire model;
- the common bar and sigma2_between are frozen from the 36;
- the 4 archive-pinned tests and gridMET's provisional days are listed as known exceptions.

My decision made after the dry run: Earth Engine's last-digit coordinate noise is listed as a third known exception (below).

## Running it

```
.venv/bin/python run_external.py --fires LIST.csv --out data/results_external/NAME
```

`LIST.csv` has `extract/fires.csv`'s columns. The run writes only under `data/results_external/NAME/`:
- `raw/`, `interim/`, `figures/` and `checks/`;
- the raw warehouse and the built warehouse;
- `results/`, holding the censoring weights, `h1.csv`, `h4.csv`, `common_bar_comparison.csv`, `predictions.parquet`, `scores_by_fire.csv` and `scores.csv`;
- `run_log.txt` and `run_manifest.json`.

Before a run, every frozen file and input layer is checked against `calibration/frozen/manifest.json`, which holds 307 SHA-256 sums. Before and after, the project's other data folders are listed (names, sizes, modification times) and must be unchanged. `--from` and `--to` resume or stop at a step.

The steps, in order:
1. Sampling areas (`extract/prepare_sampling_areas.py`).
2. Fire table and points (`extract/sample_points.py`).
3. Summer medians (`extract/ndvi_annual.py`).
4. Every clear scene (`extract/scene_export.py`).
5. Weather (`extract/weather.py`).
6. Ownership (`extract/point_ownership.py`).
7. Raw load (`extract/load_raw.py`).
8. The frozen NDVI band lines applied to the scenes.
9. The build (`run_sql.py` with the frozen block size and pooling).
10. Table sizes against the sampling design.
11. The scene integrity check, which stops the run if it fails (`extract/scene_integrity.py`).
12. The analysis (`external_test/analysis_step.py`):
    - censoring weights from the frozen model;
    - H1;
    - H4;
    - the common-bar comparison: first passage, the year-15 summer and the mean of years 14 to 16, under each fire's own bar and the frozen common bars;
    - the scores of the three saved fits and of severity alone, per fire.

The extraction scripts read their fire list and write their outputs where `PIPELINE_FIRES` and `PIPELINE_OUT` say (`extract/pipeline_paths.py`). With neither set, every path is the one used before, checked constant by constant.

## Environment

| What | Version or record |
|---|---|
| Python | 3.14.5 (`.python-version`), on macOS 15.7.3, arm64 |
| Python packages | `env/requirements.lock`, 151 packages as installed (`pip freeze --all`) |
| R | 4.6.1, aarch64-apple-darwin23 |
| R packages | HonestDiD 0.2.8, clubSandwich 0.7.0, fixest 0.14.2, jsonlite 2.0.0, metafor 5.2.1, sandwich 3.1.3 (`env/r-packages.csv`) |
| Earth Engine | 18 assets with their type, last update time as read on Nov 21, use and the dates the project read them (`env/earth_engine_assets.csv`) |

Earth Engine gives no version numbers for these assets. The Landsat, gridMET and MODIS collections are live and were all updated after the November extraction. A run reads them as they are on its day; the scene integrity check then compares that day's scenes with that day's summer medians. The project's Earth Engine account is in restricted mode.

## What is frozen and what is computed

**Frozen from the 36 fires.** The items I listed first:

| Item | File |
|---|---|
| NBR line, Landsat 7 to 8 | `calibration/nbr_l7_to_l8.csv` |
| NDVI band lines (pooled, not normalized) | `calibration/band_maps.csv`; the same lines at full precision in `calibration/frozen/band_lines.csv` |
| Screen cutoffs | `sql/staging/stg_point_screen.sql`: mean NBR of the 6 pre-fire summers below 0.10, or a baseline summer at or below 0, on the original NBR; the NDVI screens on the corrected NDVI |
| Pooled thresholds each fire is shrunk toward | `calibration/frozen/pooling.csv` (tau_pool per index, bin and vegetation group; bin "all" for the one threshold per fire) |
| Three saved model fits and their label cutoffs (forest 0.61, shrubland 0.15) | `data/frozen/model/`, copied from `data/results_v2/model/final_fit/` with matching checksums |

The items added by the decisions above:

| Item | File |
|---|---|
| sigma2_between, per index and bin | `calibration/frozen/pooling.csv` |
| Block size, 3,000 m | `calibration/frozen/settings.json` |
| Censoring model: the 36 fires' full and numerator coefficients (lambda 0.01) and the caps at their 1st and 99th percentiles | `censoring_model.csv`, `censoring_caps.csv` |
| Common bar: control weights; equal weight per fire, in both readings | `calibration/frozen/common_bars.csv` |

Frozen as rules or inputs that the code already fixes, found while making this list:
- **Recovery rule.** The quantile 0.10; the years-since-fire bins; two observed summers in a row, with first passage; a summer counts when it has 3 clear scenes.
- **Summer medians.** The clear-pixel rule; scale and offset; the even-count median (mean of the two middles); which satellites serve each year (Landsat 5 and 7 to 2011, 7 in 2012, 8 from 2013, 8 and 9 from 2022).
- **Sampling design.** 250 points per MTBS class and 1,000 controls; seed 42; the 1 to 5 km ring; the 10-year prior-fire window; the 30-day rule.
- **Land cover.** The NLCD layer by fire group: 2001 for older fires, 2016 for recent ones.
- **Control weights.** The entropy-balancing covariates, the floor of 100 effective controls and the 0.01 SD tolerance.
- **Control trend.** Summers at or below 0 are left out of the trend fit.
- **Codes and mappings.** The FACTS code table (`data/interim/facts_management_codes.csv`) and the owner-group mapping.
- **Input layers.** FRAP April 2026 release, FACTS Region 05, land ownership, PAD-US 4.1, MTBS perimeters and the California boundary, each file in the manifest.
- **Bootstrap.** Seeds and draw counts: 999 Webb draws, or 9,999 for the family tests.

**Computed per fire, as the method defines.**
- Control weights.
- The control trend.
- The recovery index.
- Each fire's own threshold and its block-bootstrap SE (seed 42 per fire), shrunk toward the frozen pool.
- The recovery outcomes and disturbance flags.
- The censoring weights' values for the fire's points, from the frozen model. A new fire gets fire effect 0, the average training fire, as held-out fires are scored in the model validation. A fire of the 36 keeps its own effect.

The block-size rule is still run on the list's own controls; its answer is recorded in `int_block_size` and not used.

**Computed per fire list.** These are the analyses, not inputs:
- **H1.** Stage 1's fire indicators and the centring of its covariates, with wild-bootstrap inference over the list's inference clusters.
- **H4 and the common-bar comparison.** Run on the list's older fires.
- **Scores.** Per fire, then the mean.

An interval by test inversion needs at least 3 clusters; with fewer it is marked "not computed".

**Things that stop a run, by the frozen rules.** Each would need my decision for that fire:
- a FACTS code with no rule in the code table;
- an undated CAL FIRE record from the year after ignition touching the ring;
- a fire that fails balance or keeps fewer than 100 effective controls;
- a severity class without 250 eligible pixels, or a ring under 1,000;
- a scene integrity check that fails.

**One rule that does not carry over by itself: clusters.** `sql/staging/stg_fires.sql` names the two groups of the 36 that share a cluster (CARR, HIRZ and DELTA; APPLE and EL DORADO). Every other fire is its own cluster. If two fires of an external list burned into each other, the same rule says they share a cluster, but the code will not find that on its own. The list's overlaps are in its `interim/` report, and stg_fires would need those names before the run.

## Three technical measures, so the dry run reproduces the stored values

1. **NDVI band lines at full precision.** `calibration/band_maps.csv` holds the adopted lines printed to 16 decimal places. The stored corrected medians were made from the calibration run's full-precision lines, which differ from the printed ones by at most 2.2e-16. With the printed lines, the corrected medians came back with differences up to 4.8e-15. The full-precision lines are frozen in `band_lines.csv`. They give back the stored corrected medians of all 36 fires bit for bit: 2,303,320 point-summers.
2. **The censoring model's linear predictor in fit-sized blocks.** The numerical library sums each row's terms in an order that depends on the matrix's size, so the same rows in a smaller design came back with differences up to 1.1e-16. The frozen step computes the product in blocks of the fit's own 360,832 rows, padding the last block with zero rows. Zero rows change no other row. This gives the stored weights of all 36 fires bit for bit: 358,012 natural point-years.
3. **Sampling-area layers always written as MultiPolygon** (`extract/prepare_sampling_areas.py`, commit `925bf26`). Every layer of the 36-fire file is MultiPolygon, because the writer promotes a layer when its shapes mix types. The first dry run's two perimeters came back as Polygons with the same coordinates, and their boundaries gave distances to the edge that differ in the last digits. Forcing Multi gives back the 36-fire file exactly.

## Tests and known exceptions

The suite on commit `925bf26`: 859 passed, 4 skipped, 4 errors.

The 4 errors are the known, archive-pinned tests in `tests/test_robustness.py`. They read the archived results of the first analysis (`data/results/`) and pin 27,935 stage-1 points, while the current warehouse has 27,934. They fail by design, and no expected answer was changed.

The second known exception is gridMET: it marks its most recent days provisional and revises them. Weather re-extracted from Earth Engine therefore need not match the stored Nov 8 download on those days. In the dry run one day differed per fire, 2026-09-30. Weather enters neither H1, nor H4, nor the model.

The third known exception is Earth Engine's coordinates. Since the Nov 7 extraction, Earth Engine returns the same sampled pixels, but some latitudes differ in the last digits. In the dry run, 136 of 4,000 latitudes differed by 1 to 6 units in the last place, at most 5.7e-14 degrees; all longitudes were identical. Two runs on the same day agreed with each other exactly, so a run is deterministic on its day. Everything computed from the coordinates moves accordingly; the dry run below gives each size. I accepted this exception (see the decisions above).

## The dry run

**Fires.** SHEEP COMPLEX (forest, 2010) and BULL (shrubland, 2010), drawn with seed 42 before anything was run (`docs/freeze_dry_run.md`).

**The run.** Run folder `data/results_external/dry_run_2026-11-21/`, on commit `925bf26` with a clean tree. Every step ran, extraction from Earth Engine included, in 8 minutes; the scene export took 5.3 of them. The run checked and passed:
- the sizes: 2 fires, 4,000 points and 96,000 point-summers, as the sampling design gives;
- the integrity check, which passed with the mean-of-the-middles convention on all 96,000 point-summers;
- no file outside the run folder changed.

**The check** (`external_test/compare_stored.py`, `results/dry_run_comparison.csv`). 51 items were compared with the stored values, exactly. 38 are identical:
- the fire table;
- the class areas;
- the sampling-area summary and all five sampling-area layers;
- land ownership;
- both summer-median files, byte for byte;
- all 2,022,898 scene rows;
- the corrected medians;
- every raw, staging, intermediate and mart table of the warehouse except those below. That covers the control weights and balance, the control trends, the recovery index, the thresholds, the recovery outcomes, the disturbance flags, every point-year and the fire summary.
- the block size used: 3,000 m, with the rule's own answer on these two fires, 5,000 m, recorded and not used.

The other 13 differ only through the two known Earth Engine exceptions:

| Item | Difference | Cause |
|---|---|---|
| Weather files, raw_weather, stg_weather_daily, stg_weather_water_year | one day per fire, 2026-09-30, and its water year | gridMET's provisional days |
| points.csv, raw_points, stg_points | latitude at 136 points (at most 5.7e-14 degrees); distance to edge at 82 (at most 5.4e-9 m) | Earth Engine coordinates |
| mart_point_recovery | distance to edge at 59 burned points | the same |
| NBR censoring weights | at most 3.7e-14 | distance to edge is a covariate |
| Risk, saved logistic and interaction-logistic fits | at most 1.4e-15 and 3.0e-14 | the same |
| Risk, saved constrained-boosting fit | 2 labeled points move, by 0.0002 and 0.0085 (a tree split crossed) | the same |

**What the noise changes downstream.** The stored inputs were also run through the same entry point, in `data/results_external/rehearsal_stored_inputs_2026-11-21/`; there all 51 items are identical. Against that run, the dry run's analysis tables differ as follows:

| Quantity | Largest difference |
|---|---|
| H1 and H4 estimates | 6e-15 |
| Recall at every budget, per fire and on average | 2.2e-16 |
| Within-fire AUC | 3.7e-6 |
| Brier score | 3.5e-6 |

Labels are identical. With two fires, H1 and H4 have 2 clusters, so their wild-bootstrap p-values are degenerate (36 possible values; ties break on rounding) and they move. Those two-fire tables test the machinery and are not results.

**The first dry run.** `data/results_external/dry_run_2026-11-21_first/`, on commit `4c9abf4`, kept for the record. It found the perimeter geometry type (technical measure 3). With that fixed, the second run gave the same coordinates as the first.

**Touched.** Only these two fires of the 36, and no new fire.

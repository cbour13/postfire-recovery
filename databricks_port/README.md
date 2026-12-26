# Summer medians on Databricks

One step of this project's pipeline, rebuilt in PySpark on Databricks and checked value by value against the original.

The step turns raw satellite readings into one summer median per point, summer and satellite. The pipeline does it with a DuckDB query, `index_medians_sql()` in [extract/band_calibration.py](../extract/band_calibration.py). The port gives the same answer for all 36 fires: 4,263,652 rows, none missing on either side, and no value more than 1.2e-16 away from DuckDB's.

The port is a check and a demonstration. The project's published results come from the DuckDB pipeline and don't use it.

## Measured results

Databricks Free Edition, serverless compute, Spark 4.2.0, 26 December 2026.

| Check, all 36 fires | Result |
|---|---|
| Input rows | 29,626,555, equal to the local files |
| Output rows | 4,263,652, one per point, summer and satellite |
| Rows missing in Spark or in DuckDB | 0 |
| Clear-count mismatches | 0 |
| Points without a matching fire | 0 |
| Rows with NBR or NDVI outside -1 to 1 | 18, the same 18 as in DuckDB |
| Time, in 6 batches | 34.9 s computing and saving, 39.1 s checking |

| Column | Largest difference from DuckDB |
|---|---|
| red | 1.1e-16 |
| nir | 5.6e-17 |
| swir2 | 2.8e-17 |
| NBR | 1.1e-16 |
| NDVI | 1.1e-16 |

The limit was set at 1e-9 before the first run. Differences this small are floating-point rounding. The time leaves out the notebook's setup and summary cells.

The 18 out-of-range rows are all NDVI values from Landsat 7 in summer 2023, in one fire (Honeydew, 2003). They come from readings with negative red or near-infrared reflectance. They are reported, not clipped.

## Run output

The end of the notebook's last cell, after the final batch:

```
PASS  one result per finished fire: 36 results, 36 fires
PASS  input rows, all finished fires: 29,626,555 here, 29,626,555 locally
PASS  one row per point, summer and satellite, all finished fires: 4,263,652 rows, 4,263,652 distinct keys, 4,263,652 when checked
largest difference from DuckDB: red 1.1102230246251565e-16, nir 5.551115123125783e-17, swir2 2.7755575615628914e-17, nbr 1.1102230246251565e-16, ndvi 1.1102230246251565e-16
rows out of range: 18
time in 6 batches: 34.9 s saving, 39.1 s checking

Spark 4.2.0 | 36 of 36 fires finished
```

## The calculation

- A reading is clear when NIR and SWIR2 are both zero or more. The band medians, the NBR median and the clear count use only clear readings. The NDVI median uses every reading.
- Groups with fewer than 3 clear readings are dropped.
- The median is exact, and an even count averages the two middle values.

Two things needed care in Spark:

- **Filtered medians.** DuckDB writes `median(red) FILTER (WHERE ...)`. The port sets the other readings to null with `F.when`, and Spark's `median` skips nulls.
- **Division by zero.** Spark stops with an error in its default ANSI mode, while DuckDB returns infinity, or NaN for 0/0. The port returns DuckDB's answers. None of the 29,626,555 readings has a zero divisor, so the notebook tests this on made-up numbers.

## How the comparison works

- The reference is the pipeline's own function, imported rather than copied, and run on the original raw files.
- The notebook reads the saved Delta table back and joins it to the reference with a full outer join, so a row missing on either side is counted.
- Every number is counted per fire and stored in a Delta table, `fire_results`.
- Fires run in batches of 6. A fire counts as finished only when its rows are saved and all its checks have passed. Finished fires are skipped on the next run, so a quota cutoff loses at most one batch.
- The checks were themselves tested on a local Spark 4.1.0 with planted faults: a value off by 2e-9, a missing reference row, a clear count off by one, a value set to null, a lost input row and a calculation without the clear rule. Each was caught. The scripts for those tests are not in this repository.

## Files

| File | What it does |
|---|---|
| [prepare_fires.py](prepare_fires.py) | Runs locally. Merges each fire's raw files into one, writes the DuckDB reference, and exports the point and fire tables |
| [index_medians_notebook.py](index_medians_notebook.py) | Databricks notebook. Computes the medians, saves them to Delta, checks them, and summarizes them by fire and burn severity |

The summary by severity is descriptive: every sampled point, no weights, no screening and no correction between satellites. It should not be quoted as a project result.

## How to run it

The raw readings and the warehouse are not on GitHub, so this needs a local copy of the project's data. The steps that produce it are in the [main README](../README.md#reproducing).

1. Prepare the files, from the project folder. This writes 75 files (402 MB) to `databricks_port/data/`, which git ignores.

   ```
   .venv/bin/python -I databricks_port/prepare_fires.py all
   ```

2. In the Databricks SQL editor, create a place for them.

   ```sql
   CREATE SCHEMA IF NOT EXISTS workspace.forest;
   CREATE VOLUME IF NOT EXISTS workspace.forest.raw;
   ```

3. Upload them with the Databricks CLI, signed in under a profile of your own.

   ```
   databricks fs cp databricks_port/data dbfs:/Volumes/workspace/forest/raw --recursive --overwrite --profile <profile>
   ```

4. Import `index_medians_notebook.py` into the workspace, attach serverless compute and click **Run all**. Each run does one batch. Run it again for the next one, or set `BATCHES_PER_RUN` to 6 in the settings cell to do them all.

If the catalog is not called `workspace`, change the name in the commands above, in the notebook's settings cell and in its SQL cell. If a check fails, the notebook names the fire and the check, and stops.

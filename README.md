# Post-fire recovery in large California wildfires, 2002–2020

How burned land in 36 large California wildfires recovered on its own, measured from Landsat imagery of 1995 to 2026 against unburned land nearby, with a model that flags land unlikely to recover without help, tested once on 20 new fires drawn at random.

**[Open the live map](https://cbour13.github.io/postfire-recovery/)**: the model's risk maps, one fire at a time. **[Open the Tableau dashboard](https://public.tableau.com/views/Post-FireRecoveryinCaliforniaWildfires20022020/Shareofslow-recoveringlandfoundateachfieldbudget)**: recovery by severity, and the model compared with severity.

![Weighted median NBR recovery index by year since fire for each MTBS severity class, in forest fires and in shrubland fires](docs/figures/day4_curves_by_severity.png)

*Weighted median recovery index by year since fire, by MTBS severity class (1 unburned to low, 4 high); dashed lines are the median bars. Years 1 to 6 use all 36 fires, years 10 to 16 the 18 older fires only.*

## Key findings

- **High severity lowers the year-3 recovery index.** High-severity points sit 0.61 lower on the recovery index at year 3 than points in the lowest class (unburned to low) in the same fire. This replicated on 20 new fires (−0.612), though it is partly built in, since severity classes come from the same index.
- Who looks recovered depends on how recovery is measured. The pre-registered gap between forest and shrubland is largely a property of the ratio index (exploratory, and not reproduced on the 20 test fires). Shrubland's low pre-fire NBR amplifies noise and lowers its bar: the shortfall its bar allows is 3.7 times forest's in index units, but only 1.3 times in raw NBR.
- A model adds a modest gain over severity alone. At a 20% field budget it finds 6.1 percentage points more recall in validation (Holm p = 0.021), and the pre-set reading held on the external test (+0.064). The gain sits in shrubland, and the typical fire's lead is small (median +0.020).
- Shrubland recovery tracks rainfall; forest's doesn't. Each 10 points of normal rain went with a 0.017 faster yearly rise in shrubland's recovery index, and almost none in forest. This is exploratory, and part of it is short-lived greening that fades the following year.

Full results, caveats and limits: [docs/findings.md](docs/findings.md). The model: [docs/model_card.md](docs/model_card.md).

## Data and method

- **Data:** 36 fires (18 from 2002–2010, 18 from 2017–2020) in 33 independent clusters, with 29,648 burned points and 24,439 unburned control points 1 to 5 km outside each fire. Landsat 5, 7, 8 and 9 (Collection 2), read through the Google Earth Engine API: 29.6 million cloud-free scene-points.
- **One scale across satellites:** a cross-sensor calibration puts older Landsat sensors on the Landsat 8 scale, checked on held-out years, burned land and an independent sensor (MODIS).
- **Recovery index:** each burned point's NBR against its own pre-fire level, adjusted by how matched unburned controls changed in the same summer. A point counts as recovered when it reaches the range of its fire's unburned land for two summers in a row.
- **Model:** predicts which points will be slow to recover, using fire-grouped cross-validation with nested tuning and a selection rule set in advance.

## Pre-registration, validation and reproducibility

- Five hypotheses were pre-registered before any result ([docs/hypotheses.md](docs/hypotheses.md)), and tested with Holm's adjustment.
- Every departure from the plan is dated and explained ([docs/deviations.md](docs/deviations.md)).
- The pipeline was frozen and tagged (`frozen-for-external-test`), then tested once on 20 fires drawn with a seed and success rule committed in advance.
- An independent review checked the findings and the model card against the result files: it found no transcription error and raised 27 interpretive issues, each acted on and logged.
- One command reruns the analysis from the warehouses, and a full rerun from the warehouses reproduced every result. The code has 918 Python tests and 17 SQL tests, which every warehouse build runs. Of the Python tests, 910 pass; 4 Earth Engine tests run only with `pytest --ee`, and 4 that compare with the archived first results stop with an error since the rerun.

## Repository

| Folder | What it holds |
|---|---|
| `extract/` | Earth Engine extraction, sampling, sensor calibration |
| `sql/` | The DuckDB warehouse: staging, recovery rules, intermediate models |
| `analysis/` | Recovery analysis, hypotheses, robustness checks, rain model |
| `model/` | The slow-recovery model: labels, folds, fits, checks |
| `external_test/` | The external test's rules and evaluation |
| `calibration/` | Sensor calibration lines and frozen files |
| `databricks_port/` | One pipeline step, the summer medians, rebuilt in PySpark on Databricks |
| `docs/` | Findings, model card, hypotheses, deviations, limits, references |
| `tests/` | The test suite |
| `env/` | Pinned Python and R environments |

The Databricks port gives the same medians as the pipeline's DuckDB query for all 36 fires: 4,263,652 rows, none missing on either side, and no value more than 1.2e-16 apart ([measured results](databricks_port/README.md#measured-results)).

`data/` is not in the repository (about 15 GB). See [Reproducing](#reproducing).

## Reproducing

Requirements: Python 3.14.5 (`env/requirements.lock`), R 4.6.1 (`env/r-packages.csv`), and a Google Earth Engine account (noncommercial use). Run every command from the project folder, in the project's Python environment.

```bash
# 1. Extract (hours in Earth Engine's restricted mode). There is no single command:
#    run these in order. docs/freeze.md lists the first seven as the frozen pipeline.
python extract/prepare_sampling_areas.py     # sampling areas around each fire
python extract/sample_points.py              # fire table and sample points
python extract/ndvi_annual.py                # one median per point and summer
python extract/scene_export.py --all         # every clear scene, for the sensor calibration
python extract/weather.py                    # weather at each fire
python extract/point_ownership.py            # land ownership
python extract/load_raw.py                   # load the raw tables into the warehouse
python extract/band_calibration.py --adopt pooled --used-for ndvi   # the adopted NDVI calibration
python extract/weather_firewide.py           # fire-wide weather for the rain model
python extract/model_predictors.py           # the model's extra predictors

# 2. Build the warehouses (about 3 minutes: 11 builds of about 15 seconds each)
python run_sql.py                            # the main warehouse
python run_sql.py --screen-scale corrected-translated   # then the 10 robustness builds,
python run_sql.py --screen-scale corrected-registered   # one command each
python run_sql.py --nbr-screen 0.05
python run_sql.py --nbr-screen 0.15
python run_sql.py --nbr-correction none
python run_sql.py --block-size 2500
python run_sql.py --ndvi stored
python run_sql.py --correction-groups forest
python run_sql.py --trend-cutoff 0.03
python run_sql.py --trend-cutoff 0.05
python analysis/builds_summary.py            # records each warehouse's checksum, which step 3 checks

# 3. Run the full analysis (about 8 hours, 6.5 of them the model's 990 fits)
python analysis/run_all.py

# 4. Run the external test on a fire list
python run_external.py --fires <LIST.csv> --out data/results_external/<NAME>
```

Step 3 also needs the archived first run (`data/archive_v1/` and `data/results/`), which it compares with, and one of its steps (LandTrendr) calls Earth Engine. Step 3 reproduced every result on Nov 22 to 23, 2026, starting from the saved warehouses. Step 1 has not been rerun end to end as one sequence.

## Limits

- **"Recovered" depends on the measure.** It means reaching the range of a fire's unburned land on a ratio index, which favours land with a low baseline. NBR may not tell regrowing forest from shrubs: in severely burned conifer forest in the Blue Mountains of Oregon and Washington, outside California, a fast NBR recovery went with shrub cover more than with young conifers (Celebrezze et al., 2024).
- **The sample.** The 36 fires were chosen by hand; the external test drew 20 at random. The shrubland results describe shrubland fires in three ecoregions of coastal and southern California, and shrubland elsewhere, such as the Sierra Nevada, may recover less.
- **Associations, not causes,** and with few independent clusters, especially for the long-run results (9 fires per vegetation group).
- **Not every sensor check passed.** The NBR correction made shrubland agree worse with MODIS, an independent sensor, and the NDVI correction failed its tolerance in seven cells. See [Limits in docs/findings.md](docs/findings.md#limits).

## How AI tools were used

I developed this project with Claude Code to speed up the work, acting as director, editor and supervisor; the research design, decisions and review were mine.

## Data sources

MTBS, Landsat Collection 2 (USGS), gridMET, PRISM, NLCD, CSRL Soil Properties, USDA Forest Service FACTS, PAD-US, CAL FIRE FRAP, MODIS MCD43A4, SRTM, EPA Level III ecoregions, JRC Global Surface Water and the U.S. Census Bureau's TIGER state boundary. Full references: [docs/references_checked.md](docs/references_checked.md).

## Licence

The code is under the MIT License ([LICENSE](LICENSE)). The data sources keep their own terms.

## Author

Christian Bour

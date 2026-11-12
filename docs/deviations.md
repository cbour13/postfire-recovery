# Deviations log

A dated log of every departure from the pre-registration (`docs/hypotheses.md`, `docs/plan.md` version 12) and of each decision in plan brief version 13, section 3, with its reason. Newest entries at the bottom. Nothing here is edited after the fact; a change of mind gets a new dated entry.

## Decisions fixed in plan brief v13 (Nov 11, 2026)

Criterion for all of them, as stated in the brief: the highest-quality project, whatever it costs in time or compute. They are final for this run.

| # | Decision | Reason |
|---|---|---|
| D1 | NDVI: the exact fix. Every clear scene is converted by its own satellite's conversion, then the summer median is taken. | The shift method, which corrects the stored median by a weighted average of the two sensors' shifts, failed its simulation test (mean absolute error 0.003 to 0.005 at the fitted offsets against a limit of 0.001), because the merged median is one or two actual scenes that shift by their own sensor's amount. |
| D2 | NDVI conversion fitted on unadjusted NDVI, Landsat 8 as the reference scale, form chosen by the rule in 5.1. | The stored NDVI carries the Roy et al. (2016) OLS band adjustment for Landsat 5 and 7, which leaves gaps of -0.030 (forest) and -0.015 (shrubland) against Landsat 8; fitting on the unadjusted values avoids stacking two corrections. |
| D3 | Scene export: every clear Landsat 5 and 7 scene through 2012; Landsat 8 and 9 for 2022 to 2026 only if the 8-against-9 check fails. | D1 needs per-scene values; the stored data hold only summer medians. |
| D4 | Plan for Earth Engine's restricted mode. | The project exceeded its noncommercial quota until Dec 1. |
| D5 | Tolerance 0.005 for a vegetation group's mean gap, 0.01 for any fifth of level, equivalence margin 0.01 for the MODIS test. | Same tolerances as the Nov 10 NBR calibration, fixed before the new checks run. |
| D6 | All four checks of the NBR correction: other years, freshly burned land, MODIS end to end, Landsat 8 against 9. | The applied NBR map was validated on 2013 to 2016 pairs only, with Landsat 5 treated as Landsat 7. |
| D7 | A failed check follows the ladder in 5.2; otherwise stop. | Pass rules are never changed after a result is seen. |
| D8 | Level rules that decide inclusion use original values; change rules and outcome rules use corrected values. | Evaluating the baseline screens on mapped values let 1,011 points into the sample (502 burned, 509 controls) whose raw baselines sit at or below 0 or below 0.10 and whose recovery indexes are unstable (SD of the post-fire index about 0.6 to 1.0 against 0.1 to 0.25 for the registered sample). |
| D9 | The main sample is the pre-registered sample; one robustness build applies era-consistent cutoffs to every fire. | Keeps the registered design; the robustness build shows what the cutoffs' scale dependence does. |
| D10 | Block size from the registered rule on each build's own data, no hard-coded value; one robustness build holds 2,500 m. | The rebuilt warehouse's correlogram gave 2,250 m against the 2,500 m typed into `analysis/stage1.py`, which stopped the Nov 11 rerun. |
| D11 | Results on corrected data are the main version; the archived results are reported beside them as a dated deviation. | The corrected data remove a sensor artefact that the pre-registered analysis could not separate from the 2013 drought. |
| D12 | Order: NBR checks, sample rules, NDVI, then one rerun. | Each step's gate is checked before the next depends on it. |
| D13 | Rain: the specification in 5.5 (exploratory; H3 stays as registered). | A yearly change model with fire and years-since-fire effects uses the weather data more fully than the two-year mean. |
| D14 | "Slow" keeps the registered label and primary score; scoring against the actual year-15 outcome is added. | Shows whether the year-3 label and the outcome it stands for agree on which fires the model helps. |
| D15 | Feature sets B and C added, pre-specified in 5.6. | Fixed before any result on the corrected data. |
| D16 | Two candidate models added; the headline model chosen by the existing one-standard-error rule; a final fit saved. | Fixed before any result on the corrected data. |
| D17 | 20 external test fires as an untouched test set, run last. | A test on fires that played no part in any choice. |
| D18 | Branch `sensor-harmonization`, commits at phase ends, no push; a read-only backup with checksums. | Code and data safety. |
| D19 | This brief is version 13. | Replaces version 12 of `docs/plan_brief.md`. |

## Dated departures from the pre-registration

- **2026-11-10.** NBR for summers through 2012 is mapped to the Landsat 8 scale (Landsat 8 = 0.02164 + 0.97795 x stored; one pooled line fitted on 260,551 Landsat 7 and 8 pairs from 2013 to 2016, with Landsat 5 treated as Landsat 7), behind a default-on switch in `run_sql.py`; the original value is kept in `nbr_raw`. Reason: the sensor-switch check of Nov 9 found older shrubland's recovery index dropping 0.27 beyond a typical year at the 2012 to 2013 switch, which could not be separated from the 2013 drought. Pre-registration: raw NBR throughout. Note: the same build evaluated the inclusion screens on the mapped values (see D8); corrected in Phase 3 of brief v13.
- **2026-11-11.** The shift-method NDVI correction was not applied (gate 4a failed; see D1). NDVI stays as stored until Phase 4 of brief v13.
- **2026-11-11.** The rebuilt warehouse's block size is 2,250 m by the registered rule, not the 2,500 m recorded on Nov 8 (see D10). The newly kept controls' extreme recovery indexes pulled the 0 to 250 m correlation from 0.52 to 0.10.
- **2026-11-11 (Phase 0).** `data/results/` restored to the archived Nov 8 to 9 results; new results go to `data/results_v2/`. The NBR map coefficients moved from the git-ignored `data/raw/nbr_calibration.csv` to the tracked `calibration/nbr_l7_to_l8.csv` (same values). No result changed.
- **2026-11-12 (Phase 1, technical).** Stage 1 reads the bootstrap block size from the build (`int_block_size`) instead of a typed-in 2,500 m (D10); `run_sql.py --block-size M` fixes it for a robustness build and keeps the rule's answer as `block_size_rule_m`. The pre-trend F test takes its cluster count from the data (33, unchanged); the sensor-switch test takes the first Landsat 8 summer from the build (2013, unchanged); LandTrendr's source check compares with `nbr_raw`. Seeds, draw counts, level, test size and horizon live in `analysis/config.py` (values unchanged, pinned by a test). Robustness stops on a missing build instead of copying old rows; plot scripts fail on a missing input; `day4_curves_older_recent.png` has one writer. New SQL tests: one row per key in every table, the fixed row counts, NBR in range. Earth Engine tests run only with `pytest --ee`. A rebuild of the main specification reproduces the warehouse on every shared column. No result changed.

# Specification: which predictions the risk maps show, and the 56-fire maps

**Written on Nov 26, 2026, from 23:00 until the commit that adds this file. That was after the study's results, the external test, the freeze, the risk-map pilot and the in-sample check (`docs/in_sample_check_spec.md`) had all been seen. Committed before any of it is coded, tested or run.**

Christian made the choice below after the in-sample check read **"not essentially unchanged"** under the rule set beforehand. In that check, 27 of the 36 training fires had a top-20% overlap below 95%, or a rank correlation below 0.99, in at least one of the five repeats.

This is new work, added after the results. It changes no result. The frozen model, `docs/findings.md`, `docs/model_card.md`, the frozen pipeline and every dated log stay as they are. Everything is written under `data/exports/risk_maps/` (git-ignored), except the new code and its tests. Where the request leaves a detail open, the reading taken is marked **(reading)**.

## 1. Which predictions (Christian, Nov 26)

- **The 20 external fires:** the frozen logistic (`data/frozen/model/final_fit.joblib`), as in the external test. These are labelled "out-of-sample".
- **The 36 training fires:** two versions for every predicted pixel.
  - **Held-out (the default)** for the display, the rank file, the disagreement layer and the points. It is the mean of five risks, one per repeat of the fold assignment (`data/results_v2/model/model_folds.csv`, seeds 42 to 46). Each risk comes from the fit of the in-sample check that left out this fire's fold: `model/final_fit.fit_final` on the labeled points of every fire outside the fold, with the frozen fit's labels, weights and cutoffs. The mean is taken over the repeats in order 0 to 4 **(reading)**.
  - **Frozen (in-sample)**, kept beside it under its own name, so the choice can be reversed without a rerun.
  - File names and metadata say "held-out" or "frozen (in-sample)".

### Gate before any training-fire output

At each training fire's kept burned points, the mean held-out risk computed this way must equal `predicted_risk` in the Tableau export (`data/exports/tableau/points.csv`).
- **(reading)** "Equal" means within 1e-12, the risk check's tolerance.
- `points.csv` holds a risk only at the 27,929 labeled points, so those are compared.
- If any point differs, **no training-fire output is written**, and this is reported. The external fires go on.

**Note written before the gate is run.** `points.csv`'s training risk is the mean of the validation's out-of-fold predictions. The validation re-chose the label cutoffs in each fold (forest 0.46 to 0.63, shrubland -0.03 to 0.38). The in-sample check's fits use the frozen cutoffs (0.61 and 0.15). The two are therefore different fits, and the gate is expected to fail. It is run as written all the same.

### Second check, added by me

At each training fire's stored burned points, the held-out risk from the pixel's inputs must equal the held-out risk from the stored inputs, within 1e-12. This is the held-out counterpart of the risk check at the stored points.

## 2. Extraction for all 56 fires

- **The faster route** (Christian, Nov 25, side test; Nov 26, go-ahead).
  - Each pre-fire summer composite (years -6 to -1) and each pre-fire scene (the satellites the stored medians used) is downloaded once per fire with `computePixels`. The grid is the 30 m EPSG:4326 grid the points were read on.
  - Each download is held in memory, sampled at the fire's eligible pixels, and dropped. No downloaded window is written to disk. The sampled rows are kept.
  - Downloads are split into strips of whole rows when a window would exceed 30,000,000 bytes or 10,000 cells on a side. Those are the limits the Earth Engine client documents for downloads: 32 MB and 10,000 cells. If Earth Engine still refuses a strip as too large, it is halved and asked again.
- **(reading) Pixel lists and terrain and land cover stay on the pilot's route.** The side test compared composites and scenes only.
  - The eligible and perimeter pixel lists come from `sample` over the stored regions, in bands of rows.
  - Elevation, slope, aspect and NLCD come from `reduceRegions(first, scale 30)` per 2,000 pixels.
  - Both were checked at the stored points in the pilot, and both are checked again for every fire.
- **The four pilot fires** reuse what is on disk: their pixel lists and inputs, and the side test's downloaded windows. These windows were written by the side test before this rule; they are left in place, and nothing new is downloaded for these fires.
- **Resumable.** Every Earth Engine request's rows are a part on disk, and a rerun skips them. A fire with a finished summary and all its files on disk is skipped.

## 3. The check at the stored points, for every fire

As in the pilot (Christian, Nov 25, decision 2a), against the frozen fit, before any output of the fire is written:
- the raw inputs must be identical: MTBS class, terrain, land cover, the summer medians and counts, the corrected medians, every clear scene's bands and QA;
- northness, baseline NDVI, the screen outcome, ownership, and the fire's acres and group must be identical;
- distance to the edge must be within 1e-6 m;
- risk must be within 1e-12 of the frozen fit's prediction at the stored inputs.

A fire that fails gets no outputs. The run carries on with the others and reports it. The tolerance is not loosened, and a failing fire is not moved to the other route.

## 4. Outputs per fire, in `data/exports/risk_maps/`

The name is `<fire>_<event_id>_<tag>_<ending>`.
- The tag is `out-of-sample` (external), `held-out` or `frozen-in-sample` (training risk files), or `training` (training files that hold no risk).
- Every image is on the fire's MTBS 30 m grid window, as the pilot's display. The perimeter's pixel bounds give the window, and one image pixel is one model pixel.
- One `_map.json` per fire gives the four corners in WGS84, every file with its tag and encoding, the colour scales, and the pixel counts by reason.

**a. GeoTIFFs**
- The risk GeoTIFF is float32, with -9999 where there is no prediction. A training fire gets two: held-out and frozen (in-sample).
- The reason GeoTIFF is uint8, with the pilot's codes and 255 outside the perimeter.

**b. Display PNGs**
- These use the Nov 26 colour scale: inferno from 1.0 to 0.15, risk 0 to 1 linear, not assessed `#c5c5c5`, transparent outside the perimeter.
- A training fire gets two: held-out (the default) and frozen (in-sample).

**c. Severity PNG**
- Its colours are the same ramp sampled at the four class midpoints: class 1 at 0.125, 2 at 0.375, 3 at 0.625 and 4 at 0.875.
- Every pixel inside the perimeter with MTBS class 1 to 4 is coloured, predicted or not, water included **(reading)**.
- Every other pixel is transparent **(reading)**.

**d. Rank PNG**
- An 8-bit grey-plus-alpha PNG. On predicted pixels the grey value is `ceil(100 x n_ge / N)`, from 1 to 100:
  - `n_ge` is the number of the fire's predicted pixels whose risk is at or above this pixel's;
  - `N` is the number of predicted pixels.
- So "top X%", for a whole number X, is exactly `value <= X`. Pixels tied at the line are left out, as in the top-20% rule.
- Pixels with no prediction have alpha 0 (value 0).
- A training fire gets two: held-out and frozen (in-sample).

**e. Hover inputs**
- One gzipped binary per fire, `_inputs.bin.gz`, little-endian, one full-grid array per field (row-major over the window), in this order:

| Field | Type and scale | No value |
|---|---|---|
| severity class | uint8, as stored | 0 |
| slope | uint8, whole degrees as stored | 255 |
| elevation | int16, whole metres as stored | -32768 |
| northness | int16, x 10,000, rounded half up | -32768 |
| distance to edge | uint16, metres, rounded half up | 65535 |
| baseline NDVI | int16, x 10,000, rounded half up | -32768 |

- Values are given on predicted pixels only. The JSON gives the layout.

**f. Points GeoJSON**
- The fire's kept burned points only, at their stored coordinates (6 decimals).
- Fields:
  - `point_id`, `event_id`, `fire_name`, `sample`;
  - the risk: `risk_held_out` and `risk_frozen_in_sample` at a training fire, `risk_out_of_sample` at an external fire;
  - `labeled`, `slow`, `label_weight`.
- The labels come from the same sources as the Tableau export: `model_labels.csv` (training) and the external run's `predictions.parquet`. They are checked against `points.csv`.
- At the stored points, the held-out risk is computed from the stored inputs.

**g. Disagreement PNG (definition 1, outside the severity band; from the default risk)**
- Among the fire's predicted pixels, a pixel's risk position is `q = (R - 0.5) / N`. R is its rank by risk from lowest, with tied risks given their average rank.
- Severity class c covers the band from `L_c` (the share of predicted pixels with a lower class) to `U_c` (the share with a class at or below c).
- The disagreement is:
  - `d = q - U_c` when q is above the band;
  - `d = q - L_c` when q is below it;
  - `d = 0` inside it.
- d lies between -1 and 1. Positive means the model ranks the pixel higher than its severity does.
- **Encoding.** An 8-bit grey-plus-alpha PNG, grey value `128 + round_half_up(100 x d)`, between 28 and 228, so 128 means inside the band. Alpha is 255 on predicted pixels and 0 elsewhere.

**No 90 m cell GeoJSON** for the new fires; the pilot's four are kept.

The README of `data/exports/risk_maps/` says this is new work added after the results, and gets one line per new field.

## 5. Report

The report gives:
- the held-out match against `points.csv`;
- the check results per fire;
- pixels by reason per fire;
- requests, time and peak disk against the estimates;
- total and per-type output sizes, and each fire's compressed hover-file size;
- anything that did not go as planned.

**Estimates written before the run:**
- about 1,400 requests for the pixel lists, 7,500 for terrain and land cover, and 8,600 on the faster route;
- about 5 hours of Earth Engine time;
- a peak disk use of about 15 to 20 GB, almost all of it the kept scene rows.

---

## Addendum, Nov 28, 2026: the training fires' held-out risk, ALAMO and THOMAS

**Written on Nov 28, 2026, from 22:52 until the commit that adds it. The text above (Nov 26) is not changed. Christian's decisions of Nov 28 were made after the 56-fire run and after the held-out gate above had failed. Committed before anything below is coded or run.** Where a detail is left open, the reading taken is marked **(reading)**.

### A1. Why the held-out risk changes (Christian, Nov 28, decision 1a)

- **The gate failed on Nov 27.** The mean held-out risk equalled `predicted_risk` in `points.csv` at 0 of the 27,929 labeled kept burned points. The largest difference was 0.338 (MILLARD) and the median 0.0135.
- **Why.** `points.csv` holds the validation's out-of-fold fits, whose label cutoffs were re-chosen in each fold. The Nov 26 text above used fits with the frozen cutoffs (0.61 and 0.15).
- **The choice.** The training-fire maps use the validation's fits. Those fits are the predictions behind the reported held-out scores, and their cutoffs never used the held-out fire.
- **When.** This choice was made after seeing the gate fail.

### A2. The validation's 30 fits

- They are rebuilt with the validation's own code and settings: the logistic regression on feature set A, with the main label and corrected scoring (`model/validate_v2.py`, `model/fit_v2.py`).
- Each fold is fitted on its training rows, labels and training weights, rescaled to mean 1, on one thread. The fit call is the one `fit_v2.run_fold` makes.
- **(reading)** The validation saved its inputs but not the fitted models. So the inputs are read from what `validate_v2.py --prepare` wrote:
  - the fold's pack, `data/results_v2/model/packs/fold_<repeat>_<fold>.pkl`;
  - the design matrix, `design.npy` with `design_columns.json`.
  - The packs are not rebuilt.
- **Two checks before the gate (added by me):**
  - each rebuilt fit must reproduce its fold's saved held-out predictions (`tasks/main__corrected__logistic__A__<repeat>_<fold>.pkl`, `p_test`) within 1e-12;
  - the set A columns that `model/final_fit.features` builds from the stored inputs must equal `design.npy`'s set A columns at every point, bit for bit. This is the function that turns a pixel's inputs into the model's columns.
- **The gate (Christian):** at every labeled kept burned point of the 36 training fires, the mean held-out risk must equal `predicted_risk` in `points.csv` within 1e-12. If it does not, the run stops and this is reported. The tolerance is not loosened.

### A3. The held-out risk at a pixel

- At every predicted pixel of a training fire, the held-out risk is the mean over the fits that held that fire out.
  - **(reading)** That is one fit per repeat, five in all, taken in repeat order 0 to 4 (as the export did).
- The frozen-fit risk stays beside it, as before.
- The second check of section 1, at the stored points, is run again with these fits, within 1e-12.
- **(reading)** In the points GeoJSON, `risk_held_out` is the same mean at the stored inputs, at every kept burned point. That includes the unlabeled points, which `points.csv` leaves blank because the validation never predicted them.
- **The Nov 26 held-out risks are not used for any output.** These are the risks from the frozen-cutoff fits: `work/heldout/`, and `work/<event_id>/full_heldout.parquet` per fire. They stay in `work/`, and the README says so. The new ones are written under their own names (`work/heldout_validation/`, and `full_heldout_validation.parquet` per fire).

### A4. ALAMO and THOMAS (Christian, Nov 28, decision 2a)

1. **Re-assemble from the files on disk.**
   - No new Earth Engine requests. Same route, same tolerances.
   - **(reading)** The failed assembly's files are moved into `work/<event_id>/failed_assembly_2026-11-27/`, not deleted.
2. **Compute the corrected medians twice in the assembly** and stop if the two differ in any value, any blank or any row.
3. **Recompute at every pixel-summer.**
   - The assembled corrected medians must equal an independent recompute at every pixel-summer of the fire, not only at the stored points.
   - **(reading)** This is the comparison the other 54 fires passed:
     - run in a separate process after the assembly;
     - recomputed from the same scene files once with DuckDB's default threads and once with one thread;
     - both must match exactly.
4. **Then the check at the stored points**, unchanged.
5. **Failures.** A fire that fails any of these gets no outputs, and this is reported.
6. **One job at a time.** Nothing else runs during the assembly or the output writing.

### A5. Outputs and checks after them

- **The 36 training fires get the outputs of section 4**, with the held-out risk of A3 as the default.
- **Every-pixel check (Christian).** After writing, for every training fire, the written risk rasters must equal an independent recompute at every predicted pixel.
  - **(reading)** It runs in a separate process. It reads each risk GeoTIFF back from disk and places its pixels by the file's own tie point and pixel size. It recomputes both risks from the fire's pixel inputs, with the 30 rebuilt fits and the frozen fit loaded from disk.
  - **(reading)** "Equal" for a float32 raster means two things:
    - each predicted pixel's value equals the recomputed risk rounded to float32;
    - the -9999 value sits on exactly the pixels without a prediction.
  - The largest float64 difference is reported beside it.
- **New fields in every fire's `_map.json`, all 56** (Christian): pixels inside the perimeter, pixels predicted, and the share predicted.
  - **(reading)** These go in `counts` as `perimeter_pixels`, `predicted_pixels` and `share_predicted`. The share is predicted / perimeter pixels and is not rounded.
  - The first two are already there. The 20 external fires' JSON files are rewritten only to add the share, and their recorded checksums are updated.
- **The report** gives:
  - the largest difference between the held-out and frozen risk at each training fire's predicted pixels.

### A6. Housekeeping (Christian)

- **Pilot files.** Once the new SHEEP COMPLEX and HOLY training-fire files exist and pass, the Nov 25 pilot files tagged `in-sample` for those two fires are removed. The README notes the removal.
- **`.DS_Store`** goes into `.gitignore`.
- **The README of `data/exports/risk_maps/`** gets a dated section on the ALAMO and THOMAS fault. It says:
  - what happened;
  - that the cause was not found;
  - what was checked for the other 54 fires;
  - what was done here.
- **Commits.** After everything passes, the code and tests are committed, and `.gitignore`. Nothing is pushed.

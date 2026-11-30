# Specification: one robustness row without the seven recent fires that fail the older fires' written screens (ALAMO, THOMAS, APPLE, RANCH, LAKE, CARR, COUNTY)

**Written after the recovery analysis, the model validation and the external test's eligible list (`docs/external_test_spec.md`, commit `07e017b`) had all been seen, and committed before any of this row was coded, tested or run.**

This row is exploratory and labelled "added after the results were seen". It has no pass rule and no adjustment for multiple tests. The registered definitions, hypotheses and verdicts stay as they are, and `docs/findings_v2.md` is not edited.

No frozen file and no part of the external-test path changes. That covers `calibration/frozen/`, `data/frozen/`, `external_test/`, `run_external.py`, the files the freeze manifest lists, and `extract/external_*`. The row is new code only:
- `analysis/without_seven.py`;
- its tests, `tests/test_without_seven.py`, written first with hand-worked answers;
- its results, in `data/results_v2/without_seven/`.

Where the questions I set leave a detail open, the reading I took is marked **(reading)**, so it can be changed and rerun. Anything beyond those questions is marked **added by me**.

## The seven fires

ALAMO, THOMAS, APPLE, RANCH, LAKE, CARR and COUNTY are recent fires of the 36 that fail the written screens the external draw applies (`docs/external_test_spec.md`, readings for the draw):
- ALAMO, THOMAS and APPLE are mixed land cover;
- RANCH, LAKE and CARR are under 60%;
- COUNTY reburned 75% within 6 years.

Six of them are recent shrubland and one, CARR, is recent forest.

Without them, 29 fires remain in 28 inference clusters: 18 older and 11 recent. The recent fires left are 9 forest and 2 shrubland, HOLY and BOBCAT. APPLE's cluster keeps EL DORADO, and CARR's cluster keeps HIRZ and DELTA.

## 1. Membership: none of the seven in H4 or any year-15 result

- **H4's sample.** H4's own rule (`analysis/h4.py`: older fires, MTBS classes 3 and 4) is applied to the main warehouse's kept burned points. The fires in the sample are listed, and the list must contain none of the seven.
- **(reading) "Any year-15 result"** means any result judged on year 15 or later, or on a point's state in year 15. These are:
  - H4;
  - the Kaplan-Meier shares by year 15;
  - the year-15 comparisons of the follow-up checks;
  - the model's outcome score.

  Every one of them is restricted to older fires by its code. The check is in the data: each of the seven must have `fire_group` "recent", and its last post-fire summer in `mart_point_year` (2026) must come before year 15.
- **The model's outcome score.** The outcome sample is restricted to older fires (`model/outcome.outcome_sample`). The check: in the saved validation inputs (`data/results_v2/model/common.pkl`), no point of the seven is marked older.

If any check fails, the run stops.

## 2. H1, H5 and the rain model without the seven

**Data.** The main warehouse (`data/warehouse.duckdb`), NBR.

**The seven are dropped as robustness check g (without RICO, LA BREA and WALKER) drops fires** (`analysis/robustness.drop_fires`). That removes:
- their burned points;
- their post-fire summers;
- their controls' summers;
- their fire rows.

**(reading) The censoring weights are refitted on the remaining points**, as check g does (`weights="refit"`, through `robustness.censoring_weights`). The same refitted weights are used for all three quantities, so they rest on one sample and one set of weights.

The thresholds do not enter H1, H5 or the rain model. All three use the recovery index, not the bar, so the thresholds are not recomputed.

**Draws.** 999 Webb draws, seed 42, as for the other robustness rows.

**a. H1, stage 1.** The severity-4 coefficient at year 3:
- the fit is `robustness.stage1_part` (`stage1.fit_main`);
- weights are the area weight times the year-3 censoring weight;
- the p-value is from the wild cluster restricted bootstrap (`wild_bootstrap.wcr_test`): two-sided, the share of draws with a larger absolute t, as in the robustness table;
- the interval is by test inversion (`stage1.wcr_interval`).

**b. H5, recent minus older.** Stage 2's recent coefficient, fitted on the fire effects of that stage-1 fit: unweighted, with CR2 standard errors and Bell-McCaffrey degrees of freedom (`stage2.design`, `stage2.fit`).
- **(reading)** H5 is tested as registered and as in every robustness row's M4, by CR2 with Bell-McCaffrey degrees of freedom. It has no Webb draws.
- The interval is `stage2.fit`'s t interval: estimate plus or minus t(0.975, df) times SE.

**c. The rain model, versions (a) and (g).** The model is `analysis/rain_model.py` unchanged:
- the same sample rule (`point_years`) and the same fire-wide weather (`rain/weather_water_year.csv`);
- the same design (`design`), the same fit (`wls`) and the same bootstrap (`wcr_test_and_interval`);
- the seven fires' point-years are left out;
- the bootstrap is called with 999 draws and seed 42.

What is reported:
- **Version (a):** the percent-of-normal slope (`pct_per10`), with the temperature anomaly beside it.
- **Version (g):** the forest slope, the shrubland slope and the shrubland-minus-forest difference. The check that the model's two forms agree (`fit_version`) is kept.
- **(reading)** The weights are the area weight times the refitted censoring weight at year t (above).

**The "with" column** is computed by the same code on all 36 fires, with the saved censoring weights and 999 draws. It must reproduce:
- for H1 and H5: the saved main row of the robustness table (`robustness.csv`, variant `main`), to within 1e-9;
- for the rain model: the saved estimates and cluster standard errors (`rain/rain_model_coefficients.csv`), to within 1e-9.

If either fails to reproduce, the run stops. The saved values at 9,999 draws, the registered ones for H1 and the main ones for the rain model, are reported beside the "with" column.

**Added by me:** the censoring model is also refitted on all 36 fires by the same refit and compared with the saved weights (largest gap). If they agree, the "with" and "without" columns differ only through the seven fires.

## 3. The model, from the saved validation predictions, no refit

**Source.** `data/results_v2/model/calibration_by_fire.csv`, which `model/report_v2.py` saved from `model/validate_v2.py`'s held-out predictions. It has one row per repeat, fold, model, feature set and held-out fire, with that fire's primary score: the share of its slow weight caught in the top 20% of its weight.

Check: a fold's mean over its held-out fires must reproduce `fold_scores.csv`'s main score, to within 1e-12, for every fold of the four models below. Otherwise the run stops.

**Why leaving out the seven's test points is leaving them out of the mean.** Each fire's score uses only its own points (`model/scores.fire_table`). Its labels and weights are set by the training fires. So leaving out the seven's test points leaves every other fire's score as it was, and removes the seven from the mean over fires.

**Models.** Each is set against severity alone:
- the logistic on set A;
- the interaction logistic on set A;
- constrained boosting on set A.

Set A is each model's chosen set (`choice.csv`).

**Overall.** For each of the 30 folds:
- the mean score over its held-out fires that are not among the seven;
- the model minus severity.

Then the corrected resampled t-test (`model/compare.corrected_ttest`) over the folds.

**Recent shrubland.** The same, with the mean taken over a fold's held-out recent shrubland fires:
- with the seven: the 8 recent shrubland fires, which between them are held out in all 30 folds;
- without them: HOLY and BOBCAT, which are held out in 10 folds.

A fold with no such fire is left out, as `report_v2.older_recent` leaves out folds where a score is undefined.

**(reading) The correction's ratio** is the registered test-to-train ratio in clusters, 0.2 (`report_v2.test_to_train_ratio` on `model_folds.csv`, 33 clusters), unchanged.
- The models were trained with the seven's clusters in their training folds, so the training side is unchanged, at 27.5 clusters on average.
- Setting only the scored clusters against that training side (4.67 on average) would give 4.67 / 27.5 = 0.17 and a narrower interval. Recomputing the ratio on the 28 remaining clusters gives 4.67 / 23.33 = 0.2 again.
- Keeping 0.2 is the more conservative reading, and it is the one `without_three_fires.csv` used.

**(reading) The correction's 1/J** uses the number of folds that enter, as `report_v2.older_recent` does:
- 30 overall;
- in recent shrubland, the folds holding at least one of the fires averaged.

**Each recent shrubland fire's own lead.** From `by_fire.csv`: each fire's score averaged over the 5 repeats, minus severity's, for the 8 recent shrubland fires and the three models. The seven are marked. This shows which fires carry the recent-shrubland lead.

**Stated with the result:** the models were still trained on the seven. So were their tuning, their label cutoffs and the censoring models behind the test weights, which had the seven in every training fold that did not hold them out. Only the scoring leaves the seven out.

## 4. The table

There is one row per quantity:
- H1;
- H5;
- rain (a), with the temperature anomaly beside it;
- rain (g)'s three terms;
- each model's lead overall;
- each model's lead in recent shrubland.

Each row has:
- the value with the seven and without them, each with its interval and p-value;
- the difference, without minus with;
- the fires and clusters in each column.

It is written to `data/results_v2/without_seven/table.csv`, beside the detail files:
- `membership.csv`;
- `inference.csv`;
- `rain.csv`;
- `model_folds.csv`;
- `model.csv`;
- `recent_shrubland_by_fire.csv`;
- `manifest.json`.

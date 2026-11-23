# Specification: does shrubland's lower bar hold in NBR units?

**Written on Nov 22, 2026, from 16:44 until the commit that adds this file. That was after the recovery analysis, the external test and an independent review of `docs/findings.md` had all been seen; the review's issue 3 asks this question. Committed before the check is coded, tested or run.**

The check is exploratory and labelled "added after the results were seen". It has no pass rule and no adjustment for multiple tests. No registered definition, threshold or result changes.
- Code: `analysis/bar_scale.py`.
- Tests: `tests/test_bar_scale.py`, written first with hand-worked answers.
- Results: `data/results_v2/bar_scale/`.

Where Christian's request leaves a detail open, the reading taken is marked **(reading)**, so it can be changed and rerun.

## The question

The recovery index divides a point's summer NBR by its own baseline NBR and by its fire's control trend that summer: RI = NBR / (baseline x trend). Each fire's bar is the weighted 10th percentile of its controls' RI, by years-since-fire bin, partially pooled toward its vegetation group. Shrubland's bar is lower than forest's (pooled NBR thresholds about 0.65 to 0.74 against 0.89 to 0.91).

Shrubland's baselines are low, so the same spread in NBR becomes a larger spread in RI there. The check asks whether shrubland's lower bar holds in NBR units, or comes mainly from dividing by a low baseline.

## Data

- **Warehouse:** the main one (`data/warehouse.duckdb`), NBR.
- **Control-summers:** the ones behind the thresholds (`sql/recovery_models.load_control_ri`): kept controls' post-fire summers with an RI, each with its control weight.
- **NBR:** each summer's NBR on the scale the index is built from (`stg_point_summer.nbr`), with each control's baseline (`stg_point_screen.baseline_nbr`) and the fire's control trend (`int_control_trend.trend`). **(reading)** "Raw NBR" in the request means NBR as opposed to the ratio index, not the uncorrected column `nbr_raw`.
- **Bars:** each fire's registered bar, `int_thresholds_binned.tau_pooled` for NBR, by bin.
- **Burned points:** kept burned points' baseline NBR and area weights (`mart_point_recovery`).
- **Check, or stop:** each control-summer's RI must equal NBR / (baseline x trend) to within 1e-9.

## Part 1: year-to-year spread among the controls

For each vegetation group, over control point-years in which years t - 1 and t both have an RI:
- the weighted standard deviation (control weights) of the yearly change in NBR, NBR(t) - NBR(t - 1);
- the same for the yearly change in RI;
- the weighted mean of 1 / (baseline x trend at t), the index units per NBR unit;
- the controls' weighted median baseline NBR.

**(reading) Year-to-year spread** is the spread of the change between consecutive summers, as in the review's 0.40 against 0.10 (`sensor_switch.csv`, `resid_sd`). The level's spread around a point's own mean is reported beside it.

**The split.** The ratio shrubland/forest of the RI spread is split into two parts:
- the ratio of the NBR spread;
- the ratio of the index units per NBR unit.

On the log scale, log(RI ratio) = log(NBR ratio) + log(units ratio) + a remainder. The remainder comes from the two not being independent. Each part's share of log(RI ratio) is reported.

## Part 2: each fire's bar in NBR units

For each fire and bin:
- **the bar times the baseline,** tau_pooled x the area-weighted median baseline NBR of the fire's kept burned points, as asked;
- **(reading) the bar's shortfall in NBR units,** (1 - tau_pooled) x that baseline. This is how far below its own baseline, in NBR, a burned point may sit and still be at the bar. A lower bar in index units is a larger shortfall, and the shortfall is the quantity to compare between the groups. "Bar times baseline" by itself is lower in shrubland simply because the baseline is lower.
- **(reading)** Both take the control trend as 1, that is, a summer in which the controls stand at their baseline.
- **(reading) Bins.** Every bin is reported. The 11-to-15 bin, the bar H4 is judged against, is the main one.

**The split.** The ratio shrubland/forest of the shortfall in index units, (1 - tau), is split the same way:
- the ratio of the shortfall in NBR units;
- the inverse ratio of the baselines.

The groups are compared on the median over fires.

## Reading of the result, set before it is run

**(reading)** Shrubland's lower bar "comes mainly from dividing by a low baseline" if, in the 11-to-15 bin, the baseline part is more than half of log(index-unit shortfall ratio). It "holds in NBR units" if the shortfall in NBR units is still larger in shrubland than in forest. Both can be true at once, and each is stated.

Part 1's split is reported with the same wording: whether the units part or the NBR part is the larger share of the spread ratio.

## Outputs

`data/results_v2/bar_scale/`:
- `spread_by_group.csv`;
- `spread_split.csv`;
- `bars_by_fire.csv`;
- `bars_by_group.csv`;
- `bars_split.csv`;
- `manifest.json`.

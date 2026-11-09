# Pre-registered hypotheses

Written: 2026-11-08, at the start of Day 4. The details under each hypothesis marked "Decided Nov 8" were set by Christian the same day, also before any Day 4 result.

No Day 4 result had been computed when this file was written: no Day 4 code existed, and `data/results/` did not exist. Day 3 descriptive summaries already existed (in `docs/data_quality.md` and the plan). H4's direction was visible in them: among moderate- and high-severity points (MTBS classes 3 and 4) in older fires, area-weighted and not weighted for censoring, 30.2% of forest points and 88.3% of shrubland points had recovered by year 15 (NBR).

Source: `docs/plan.md` (version 11), "Inference rules" (decided Nov 7 and Nov 8).

## Rules for the whole family

- **Main index:** the NBR recovery index. Every NDVI result, and every analysis outside H1 to H5, is exploratory.
- **Family:** H1 to H5. Each test is two-sided, even where the hypothesis names a direction.
- **Error rate:** 5% family-wise, using Holm's adjustment across the five p-values (below).
- **Clusters:** the 33 inference clusters. CARR, HIRZ and DELTA (2018) form one cluster, APPLE and EL DORADO (2020) another, and every other fire is its own.
- **Reading:** severity effects are associations, not causes. Severity follows fuel, weather and terrain, which also shape recovery.

## The two regressions behind H1, H2, H3 and H5

**Stage 1 (within fires).**
- Outcome: year-3 RI (NBR).
- Covariates: severity class, slope, northness, elevation, distance to the fire's edge, baseline NDVI, and a fixed effect for each fire.
- Weights: the inverse probability of staying uncensored to year 3 (stabilized, trimmed at the 1st and 99th percentiles). No area weights.
- Fitted with statsmodels. P-values come from a wild cluster bootstrap over the 33 clusters (wildboottest).

**Stage 2 (between fires).**
- Outcome: each fire's estimated fixed effect from stage 1 (its "fire effect").
- Regressors: rain in the first 2 years after the fire, forest vs. shrubland, and older vs. recent.
- Observations: the 36 fires.
- Standard errors: clustered by the 33 clusters, with the CR2 small-sample correction.
- A version weighted by each fire effect's precision (1 ÷ its squared standard error) is also reported.

## Hypotheses

**H1. Within fires, year-3 RI is lower at severity 4 than at severity 1.**
- Estimate: the stage 1 difference in year-3 NBR RI, severity 4 minus severity 1.
- Null: the difference is 0.
- Test: wild cluster bootstrap p-value over the 33 clusters, two-sided.
- Decided Nov 8:
  - Severity enters stage 1 as class indicators, with class 1 as the reference. H1 tests the class-4 indicator.
  - Stage 1 weights: censoring weights only.
  - Wild cluster bootstrap: Webb weights, null imposed, 9,999 draws, seed 42.

**H2. Within fires, year-3 RI falls with distance to the fire's edge.**
- Estimate: the stage 1 coefficient on distance to the fire's edge.
- Null: the coefficient is 0.
- Test: wild cluster bootstrap p-value over the 33 clusters, two-sided.
- Decided Nov 8:
  - Distance enters linearly, and the coefficient is reported per km.
  - Stage 1 weights: censoring weights only.
  - Wild cluster bootstrap: Webb weights, null imposed, 9,999 draws, seed 42.
  - Exploratory check, outside the family: the same model with log distance.

**H3. Fires with wetter first two years have higher fire effects.**
- Estimate: the stage 2 coefficient on rain in years 1 and 2.
- Null: the coefficient is 0.
- Test: CR2 cluster-robust t-test over the 33 clusters, two-sided.
- Decided Nov 8:
  - The t-statistic is compared with a t distribution using Bell-McCaffrey degrees of freedom.
  - The unweighted stage 2 is confirmatory; the precision-weighted version is secondary.

**H4. Among moderate- and high-severity points (MTBS classes 3 and 4) in older fires, forest recovers more slowly than shrubland.**
- Wording: this replaces the plan's earlier wording, "high-severity", for the same sample.
- Estimate: the share recovered by year 15 (NBR), weighted for censoring, forest minus shrubland.
- Null: the difference is 0.
- Decided Nov 8 (with only 9 forest and 9 shrubland older fires, a plain cluster bootstrap is unreliable):
  - Sample: points of severity classes 3 and 4 in older fires.
  - Model: a linear probability model of "recovered by year 15" on a forest indicator. With one indicator and an intercept, its coefficient equals the difference in weighted shares.
  - Weights: area weight × the censoring weight at the summer whose observation settled each point's status:
    - for a recovery, the observed summer after the recovery year that confirmed it;
    - for "not recovered by year 15", year 15 if year 15 was below its threshold, otherwise the next observed summer.
  - Confirmatory test: wild cluster bootstrap, Webb weights, null imposed, 9,999 draws, seed 42, clustered by the 18 older fires. Two-sided.
  - Points whose recovery interval spans year 15: counted as not recovered by year 15 (the interval's upper bound) in the main result. Rerun with them counted at the lower bound.
  - Secondary interval: the whole-pipeline cluster bootstrap, refitting the censoring weights and re-pooling thresholds in every draw, if Step 3's timing allows it. Its two-sided p-value is 2 × the smaller of (the share of draws at or below 0) and (the share at or above 0).

**H5. Recent and older fires differ in their fire effects.**
- Estimate: the stage 2 coefficient on older vs. recent.
- Null: the coefficient is 0.
- Test: CR2 cluster-robust t-test over the 33 clusters, two-sided.
- Reading: an association only, confounded with sensor era and climate. Older and recent fires are compared only over the years both have (1 to 6); the stage 1 outcome, year 3, lies inside that range.
- Decided Nov 8:
  - The t-statistic is compared with a t distribution using Bell-McCaffrey degrees of freedom.
  - The unweighted stage 2 is confirmatory; the precision-weighted version is secondary.

## Holm adjustment

1. Sort the five p-values from smallest to largest: p(1) ≤ p(2) ≤ ... ≤ p(5).
2. Compare p(1) with 0.05/5, p(2) with 0.05/4, and so on up to p(5) with 0.05/1.
3. Reject hypotheses in that order until the first p-value that fails its comparison. That hypothesis and every one after it are not rejected.

Adjusted p-values are reported as p_adj(k) = max over j ≤ k of min(1, (5 − j + 1) · p(j)).

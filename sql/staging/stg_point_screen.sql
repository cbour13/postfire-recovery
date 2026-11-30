-- One row per point: its pre-fire baseline and whether it passes the screens.
--
-- Baseline: geometric mean (exp of the mean of the logs) of the 3 baseline
-- summers, years -3 to -1, only when all 3 are valid and above 0.
-- Screens use arithmetic means over the valid summers of years -6 to -1.
-- The screens are level rules that decide inclusion. The NBR screens read the
-- original value, nbr_raw (decision D8, docs/deviations.md). The NDVI screens
-- read the build's NDVI, which is the corrected NDVI in the main build (a
-- sample rule changed before any result under it existed, docs/deviations.md:
-- the stored NDVI carries published band coefficients, so it no longer decides
-- inclusion; before that change they read ndvi_stored). The baselines the
-- recovery indexes divide by are the corrected nbr and ndvi (section 5.5 of
-- the amendment to my written plan for the second round of analysis, kept
-- outside the repository). run_sql.py --screen-scale rewrites the two NBR reads and the two NBR cutoffs for the robustness
-- builds that evaluate the NBR screens on the corrected scale.
-- Drop reasons are checked in this order and only the first is recorded:
--   private_forest             a point of a forest fire outside the public land
--                              ownership layer (the sampling rule, applied
--                              after the review of the built data; non-profit land is in the
--                              layer, so it is kept, although owner_group calls
--                              it private)
--   developed_or_farm          NLCD 21 to 24 (developed), 81 or 82 (farm)
--   baseline_incomplete        fewer than 3 valid baseline summers
--   baseline_nonpositive_nbr   a baseline NBR at or below 0
--   baseline_nonpositive_ndvi  a baseline NDVI at or below 0
--   low_ndvi                   mean NDVI over years -6 to -1 below 0.20
--   low_nbr                    mean NBR over years -6 to -1 below 0.10
-- Burned and control points are screened alike.
CREATE OR REPLACE TABLE stg_point_screen AS
WITH pre AS (
    SELECT
        point_id,
        count(*)  FILTER (WHERE period = 'baseline' AND valid) AS n_valid_baseline,
        min(nbr_raw)  FILTER (WHERE period = 'baseline' AND valid) AS min_baseline_nbr,
        min(ndvi) FILTER (WHERE period = 'baseline' AND valid) AS min_baseline_ndvi,
        -- The CASE keeps ln() away from values at or below 0; those points get
        -- no baseline anyway.
        exp(avg(ln(CASE WHEN nbr  > 0 THEN nbr  END)) FILTER (WHERE period = 'baseline' AND valid)) AS geo_nbr,
        exp(avg(ln(CASE WHEN ndvi > 0 THEN ndvi END)) FILTER (WHERE period = 'baseline' AND valid)) AS geo_ndvi,
        avg(ndvi) FILTER (WHERE rel_year BETWEEN -6 AND -1 AND valid) AS mean6_ndvi,
        avg(nbr_raw)  FILTER (WHERE rel_year BETWEEN -6 AND -1 AND valid) AS mean6_nbr,
        count(*)  FILTER (WHERE rel_year BETWEEN -6 AND -1 AND valid) AS n_valid_pre6
    FROM stg_point_summer
    GROUP BY point_id
),
reasons AS (
    SELECT
        p.point_id,
        pre.*  EXCLUDE (point_id),
        CASE
            -- Sampling removed land outside the public ownership layer from forest
            -- fires' sampling areas; this catches a point that still falls outside
            -- it (it has an ownership row, with no polygon's Own_Group).
            WHEN p.veg_group = 'forest' AND o.point_id IS NOT NULL AND o.owner_group_raw IS NULL
                THEN 'private_forest'
            -- Watered, farmed and built land isn't recovering on its own (decided before any analysis result).
            WHEN p.nlcd_class IN (21, 22, 23, 24, 81, 82) THEN 'developed_or_farm'
            WHEN coalesce(pre.n_valid_baseline, 0) < 3 THEN 'baseline_incomplete'
            WHEN pre.min_baseline_nbr  <= 0            THEN 'baseline_nonpositive_nbr'
            WHEN pre.min_baseline_ndvi <= 0            THEN 'baseline_nonpositive_ndvi'
            WHEN pre.mean6_ndvi < 0.20                 THEN 'low_ndvi'
            WHEN pre.mean6_nbr  < 0.10                 THEN 'low_nbr'
        END AS drop_reason
    FROM stg_points AS p
    LEFT JOIN pre USING (point_id)
    LEFT JOIN raw_point_ownership AS o USING (point_id)
)
SELECT
    point_id,
    CASE WHEN n_valid_baseline = 3 AND min_baseline_nbr  > 0 THEN geo_nbr  END AS baseline_nbr,
    CASE WHEN n_valid_baseline = 3 AND min_baseline_ndvi > 0 THEN geo_ndvi END AS baseline_ndvi,
    mean6_ndvi,
    mean6_nbr,
    coalesce(n_valid_pre6, 0) AS n_valid_pre6,
    drop_reason IS NULL AS keep,
    drop_reason
FROM reasons
ORDER BY point_id;

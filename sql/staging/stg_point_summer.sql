-- One row per point per summer: every raw_point_summer column plus the
-- corrected values (section 5.5 of the amendment to my written plan for the
-- second round of analysis, kept outside the repository), whether the summer
-- is valid,
-- its year relative to the fire, its period, and whether it falls inside the
-- point's natural record.
--
-- Columns for the two indices:
--   nbr_raw        the stored NBR (unadjusted bands, Earth Engine's median)
--   nbr_indexmap   the index-level line on nbr_raw through last_summer
--                  (raw_nbr_calibration), kept for robustness build 10
--                  (analysis/robustness.py numbers the builds)
--   nbr_bandmap    the band-level correction's summer median
--                  (raw_point_summer_corrected, extract/band_calibration.py)
--   ndvi_stored    the stored NDVI (Landsat 5 and 7 bands adjusted by the old
--                  tutorial coefficients)
--   ndvi_bandmap   the band-level correction's NDVI median, clipped to -1 to 1
--                  (a rule set after the first corrected build stopped on its
--                  NDVI range test: at very dark pixels a
--                  mapped red can turn negative and push NDVI above 1; the
--                  unclipped value stays in raw_point_summer_corrected)
--   nbr, ndvi      what the analysis uses, chosen by raw_correction_switches
--                  (run_sql.py --nbr-correction bandmap|indexmap|none,
--                  --ndvi corrected|stored) for the fires whose vegetation
--                  group is in groups (NULL: every fire; --correction-groups
--                  forest is build 7); other fires keep the stored values.
--
-- Summer t is June 1 to August 31 of year t.
--   year -1: the last summer that ended before ignition
--   year 1:  the first summer that starts after ignition
--   A summer between them (ignition fell inside it) straddles the fire.
CREATE OR REPLACE TABLE stg_point_summer AS
WITH timing AS (
    SELECT
        point_id,
        veg_group,
        last_natural_summer,
        CASE WHEN ignition_date > make_date(year(ignition_date), 8, 31)
             THEN year(ignition_date) ELSE year(ignition_date) - 1
        END AS year_minus1,
        CASE WHEN ignition_date < make_date(year(ignition_date), 6, 1)
             THEN year(ignition_date) ELSE year(ignition_date) + 1
        END AS year_1
    FROM stg_points
),
counted AS (
    SELECT
        s.*,
        t.veg_group,
        t.last_natural_summer,
        t.year_minus1,
        t.year_1,
        -- Years count down from -1 before the fire and up from 1 after it;
        -- there is no year 0.
        CASE
            WHEN s.summer_year <= t.year_minus1 THEN s.summer_year - t.year_minus1 - 1
            WHEN s.summer_year >= t.year_1      THEN s.summer_year - t.year_1 + 1
        END AS years_from_fire
    FROM raw_point_summer AS s
    LEFT JOIN timing AS t USING (point_id)
),
valued AS (
    SELECT
        c.*,
        cor.nbr_bandmap,
        CASE WHEN cor.ndvi_bandmap >  1 THEN  1.0
             WHEN cor.ndvi_bandmap < -1 THEN -1.0
             ELSE cor.ndvi_bandmap
        END AS ndvi_bandmap,
        CASE WHEN cal.switch_on AND c.summer_year <= cal.last_summer
             THEN cal.intercept + cal.slope * c.nbr
             ELSE c.nbr
        END AS nbr_indexmap,
        sw.nbr_correction,
        sw.ndvi AS ndvi_choice,
        (sw.groups IS NULL OR list_contains(sw.groups, c.veg_group)) AS in_groups
    FROM counted AS c
    LEFT JOIN raw_point_summer_corrected AS cor
           ON cor.point_id = c.point_id AND cor.summer_year = c.summer_year
    -- One row each (sql/tests/corrections_applied.sql).
    LEFT JOIN raw_nbr_calibration AS cal ON TRUE
    LEFT JOIN raw_correction_switches AS sw ON TRUE
)
SELECT
    point_id, summer_year,
    CASE WHEN ndvi_choice = 'corrected' AND in_groups THEN ndvi_bandmap ELSE ndvi END AS ndvi,
    CASE WHEN nbr_correction = 'bandmap'  AND in_groups THEN nbr_bandmap
         WHEN nbr_correction = 'indexmap' AND in_groups THEN nbr_indexmap
         ELSE nbr
    END AS nbr,
    clear_scenes, n_l5, n_l7, n_l8, n_l9, sensor_era,
    -- A summer counts only with at least 3 clear scenes; otherwise it is a gap.
    clear_scenes >= 3 AS valid,
    CASE WHEN years_from_fire >= -6 THEN years_from_fire END AS rel_year,
    CASE
        WHEN summer_year > year_minus1 AND summer_year < year_1 THEN 'straddle'
        WHEN years_from_fire >= 1               THEN 'post'
        WHEN years_from_fire BETWEEN -3 AND -1  THEN 'baseline'
        WHEN years_from_fire BETWEEN -6 AND -4  THEN 'pretrend'
        ELSE 'other_pre'
    END AS period,
    summer_year <= last_natural_summer AS is_natural,
    nbr AS nbr_raw,
    nbr_indexmap,
    nbr_bandmap,
    ndvi AS ndvi_stored,
    ndvi_bandmap
FROM valued
ORDER BY point_id, summer_year;

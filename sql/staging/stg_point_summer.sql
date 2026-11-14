-- One row per point per summer: every raw_point_summer column (NBR harmonized
-- to Landsat 8 for Landsat 5 and 7 summers, the raw NBR kept in nbr_raw), plus
-- whether the summer is valid, its year relative to the fire, its period, and
-- whether it falls inside the point's natural record.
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
)
SELECT
    c.point_id, c.summer_year, c.ndvi,
    -- NBR harmonization (decided Nov 10): summers through last_summer (Landsat 5
    -- and 7) are mapped to Landsat 8 equivalents, intercept + slope x NBR, the
    -- line fitted on this project's Landsat 7 and 8 overlap
    -- (extract/nbr_calibration.py), when run_sql.py's switch is on (the
    -- default) and the fire's vegetation group is one the map applies to
    -- (cal.map_groups; NULL means every group; run_sql.py --nbr-map-groups,
    -- robustness build 7). The raw value stays in nbr_raw. NDVI is never
    -- changed here.
    CASE WHEN cal.switch_on AND c.summer_year <= cal.last_summer
              AND (cal.map_groups IS NULL OR list_contains(cal.map_groups, c.veg_group))
         THEN cal.intercept + cal.slope * c.nbr
         ELSE c.nbr
    END AS nbr,
    c.clear_scenes, c.n_l5, c.n_l7, c.n_l8, c.n_l9, c.sensor_era,
    -- A summer counts only with at least 3 clear scenes; otherwise it is a gap.
    c.clear_scenes >= 3 AS valid,
    CASE WHEN c.years_from_fire >= -6 THEN c.years_from_fire END AS rel_year,
    CASE
        WHEN c.summer_year > c.year_minus1 AND c.summer_year < c.year_1 THEN 'straddle'
        WHEN c.years_from_fire >= 1               THEN 'post'
        WHEN c.years_from_fire BETWEEN -3 AND -1  THEN 'baseline'
        WHEN c.years_from_fire BETWEEN -6 AND -4  THEN 'pretrend'
        ELSE 'other_pre'
    END AS period,
    c.summer_year <= c.last_natural_summer AS is_natural,
    c.nbr AS nbr_raw
FROM counted AS c
-- One row (sql/tests/nbr_calibration_applied.sql); with none, NBR stays raw.
LEFT JOIN raw_nbr_calibration AS cal ON TRUE
ORDER BY c.point_id, c.summer_year;

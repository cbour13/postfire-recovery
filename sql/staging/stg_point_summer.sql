-- One row per point per summer: every raw_point_summer column, plus whether
-- the summer is valid, its year relative to the fire, its period, and whether
-- it falls inside the point's natural record.
--
-- Summer t is June 1 to August 31 of year t.
--   year -1: the last summer that ended before ignition
--   year 1:  the first summer that starts after ignition
--   A summer between them (ignition fell inside it) straddles the fire.
CREATE OR REPLACE TABLE stg_point_summer AS
WITH timing AS (
    SELECT
        point_id,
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
    point_id, summer_year, ndvi, nbr, clear_scenes, n_l5, n_l7, n_l8, n_l9, sensor_era,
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
    summer_year <= last_natural_summer AS is_natural
FROM counted
ORDER BY point_id, summer_year;

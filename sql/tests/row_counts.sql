-- The study's fixed sizes: 36 fires, 72,000 points (2,000 per fire) and
-- 1,528,000 point-summers, carried unchanged from the raw tables to staging
-- and the fire mart (added after an audit of the code). Returns the tables whose
-- count differs.
WITH counts AS (
    SELECT 'raw_fires_table' AS table_name, count(*) AS rows, 36 AS expected FROM raw_fires_table
    UNION ALL SELECT 'raw_fires_list', count(*), 36 FROM raw_fires_list
    UNION ALL SELECT 'stg_fires', count(*), 36 FROM stg_fires
    UNION ALL SELECT 'mart_fire_summary', count(*), 36 FROM mart_fire_summary
    UNION ALL SELECT 'raw_points', count(*), 72000 FROM raw_points
    UNION ALL SELECT 'stg_points', count(*), 72000 FROM stg_points
    UNION ALL SELECT 'stg_point_screen', count(*), 72000 FROM stg_point_screen
    UNION ALL SELECT 'raw_point_ownership', count(*), 72000 FROM raw_point_ownership
    UNION ALL SELECT 'raw_point_summer', count(*), 1528000 FROM raw_point_summer
    UNION ALL SELECT 'stg_point_summer', count(*), 1528000 FROM stg_point_summer
)
SELECT table_name, rows, expected FROM counts WHERE rows <> expected;

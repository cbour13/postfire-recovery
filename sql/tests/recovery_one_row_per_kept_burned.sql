-- mart_point_recovery has exactly one row per kept burned point, and nothing else.
WITH kept AS (
    SELECT point_id
    FROM stg_points JOIN stg_point_screen USING (point_id)
    WHERE keep AND NOT is_control
),
mart AS (
    SELECT point_id, count(*) AS n FROM mart_point_recovery GROUP BY point_id
)
SELECT point_id, kept.point_id IS NOT NULL AS is_kept_burned, mart.n AS rows_in_mart
FROM kept FULL JOIN mart USING (point_id)
WHERE kept.point_id IS NULL OR mart.point_id IS NULL OR mart.n <> 1;

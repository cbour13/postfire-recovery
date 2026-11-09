-- One row per sample point: every raw_points column, plus northness, a
-- severity label, and where the point's natural record ends.
--
-- Censoring: summer Y ends August 31. A reburn or management event dated on
-- or before August 31 of Y (month 1 to 8) ends the natural record after
-- summer Y - 1; one dated later in Y ends it after summer Y; one known only
-- by its year is treated as early (Y - 1). The earlier end wins.
CREATE OR REPLACE TABLE stg_points AS
WITH ends AS (
    SELECT
        point_id,
        CASE
            WHEN reburn_date IS NOT NULL
                THEN year(reburn_date) - CASE WHEN month(reburn_date) <= 8 THEN 1 ELSE 0 END
            WHEN reburn_year IS NOT NULL THEN reburn_year - 1
        END AS reburn_last,
        CASE
            WHEN mgmt_date IS NOT NULL
                THEN year(mgmt_date) - CASE WHEN month(mgmt_date) <= 8 THEN 1 ELSE 0 END
            WHEN mgmt_year IS NOT NULL THEN mgmt_year - 1
        END AS mgmt_last,
        reburn_date,
        mgmt_date
    FROM raw_points
),
reasons AS (
    SELECT
        point_id,
        reburn_last,
        mgmt_last,
        CASE
            WHEN reburn_last IS NULL AND mgmt_last IS NULL THEN 'none'
            WHEN mgmt_last IS NULL           THEN 'reburn'
            WHEN reburn_last IS NULL         THEN 'management'
            WHEN reburn_last < mgmt_last     THEN 'reburn'
            WHEN mgmt_last < reburn_last     THEN 'management'
            -- Both end the record at the same summer (decided Nov 8): the
            -- earlier-dated event gives the reason; same-day and year-only
            -- ties go to management.
            WHEN reburn_date < mgmt_date     THEN 'reburn'
            ELSE 'management'
        END AS censor_reason
    FROM ends
)
SELECT
    p.*,
    -- northness = cos(aspect) x sin(slope): 1 on a vertical north face, -1 on
    -- a vertical south face, near 0 on gentle slopes where aspect is
    -- unreliable. Flat ground faces no direction, so it gets 0 (decided Nov 8).
    CASE WHEN p.slope_deg = 0 THEN 0.0
         ELSE cos(radians(p.aspect_deg)) * sin(radians(p.slope_deg)) END AS northness,
    CASE p.severity_class
        WHEN 1 THEN 'unburned to low'
        WHEN 2 THEN 'low'
        WHEN 3 THEN 'moderate'
        WHEN 4 THEN 'high'
    END AS severity_label,
    -- 2026 is the last summer in the data.
    CASE r.censor_reason
        WHEN 'none'   THEN 2026
        WHEN 'reburn' THEN r.reburn_last
        ELSE r.mgmt_last
    END AS last_natural_summer,
    r.censor_reason
FROM raw_points AS p
JOIN reasons AS r USING (point_id)
ORDER BY p.point_id;

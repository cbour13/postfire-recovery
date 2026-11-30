-- One row per sample point: every raw_points column, plus northness, a
-- severity label, where the point's natural record ends, and its owner group
-- from raw_point_ownership (added after the review of the built data):
-- forest_service, other_federal,
-- state_local or private (outside the public ownership layer, or a
-- non-profit conservancy or trust).
--
-- Censoring: summer Y ends August 31. A reburn or management event dated on
-- or before August 31 of Y (month 1 to 8) ends the natural record after
-- summer Y - 1; one dated later in Y ends it after summer Y; one known only
-- by its year is treated as early (Y - 1). The earlier end wins. An event
-- dated on or before the fire's ignition date is ignored, and one that would
-- end the record at or after the last summer of data (2026) leaves it whole,
-- with censor_reason 'none' (both set after the review of the built data).
--
-- References (docs/references_checked.md):
--   Monitoring Trends in Burn Severity (MTBS), USDA Forest Service, Earth Engine copy: burned
--     area boundaries USFS/GTAC/MTBS/burned_area_boundaries/v1, read Nov 6 to 7, 2026; annual burn
--     severity mosaics USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1, band Severity, 30 m,
--     collection updated 2026-07-07, sampled Nov 7 and read again Nov 17, 2026. Class names from
--     the mosaics' metadata (Severity_class_names): 1 Unburned to Low, 2 Low, 3 Moderate, 4 High.
--     Reference: Eidenshink, J., Schwind, B., Brewer, K., Zhu, Z.-L., Quayle, B., & Howard, S.
--     (2007). A project for monitoring trends in burn severity. Fire Ecology, 3(1), 3–21.
--     https://doi.org/10.4996/fireecology.0301003
CREATE OR REPLACE TABLE stg_points AS
WITH events AS (
    -- Drop an event (its date and its year) when it is dated on or before
    -- ignition. Events known only by year are kept; the sampling step checked that their
    -- years are in or after the ignition year.
    SELECT
        point_id,
        CASE WHEN reburn_date > ignition_date THEN reburn_date END AS reburn_date,
        CASE WHEN reburn_date IS NULL OR reburn_date > ignition_date THEN reburn_year END
            AS reburn_year,
        CASE WHEN mgmt_date > ignition_date THEN mgmt_date END AS mgmt_date,
        CASE WHEN mgmt_date IS NULL OR mgmt_date > ignition_date THEN mgmt_year END
            AS mgmt_year
    FROM raw_points
),
ends AS (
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
    FROM events
),
-- 2026 is the last summer in the data: an end at or after it ends nothing.
in_data AS (
    SELECT
        point_id,
        CASE WHEN reburn_last < 2026 THEN reburn_last END AS reburn_last,
        CASE WHEN mgmt_last < 2026 THEN mgmt_last END AS mgmt_last,
        reburn_date,
        mgmt_date
    FROM ends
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
            -- Both end the record at the same summer (decided before any analysis result): the
            -- earlier-dated event gives the reason; same-day and year-only
            -- ties go to management.
            WHEN reburn_date < mgmt_date     THEN 'reburn'
            ELSE 'management'
        END AS censor_reason
    FROM in_data
)
SELECT
    p.*,
    -- northness = cos(aspect) x sin(slope): 1 on a vertical north face, -1 on
    -- a vertical south face, near 0 on gentle slopes where aspect is
    -- unreliable. Flat ground faces no direction, so it gets 0 (decided before any analysis result).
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
    r.censor_reason,
    o.owner_group,
    o.owner_group = 'forest_service' AS is_forest_service
FROM raw_points AS p
JOIN reasons AS r USING (point_id)
LEFT JOIN raw_point_ownership AS o USING (point_id)
ORDER BY p.point_id;

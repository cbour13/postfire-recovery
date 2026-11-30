-- One row per kept burned point: identifiers, model features, rain in years
-- 1 and 2, and for NBR and NDVI the recovery index at years 1, 3 and 5 and
-- the recovery outcome from sql/rules/recovery.sql (int_recovery).
--
-- ri_y1/3/5 are NULL when that summer isn't observed (a gap, or after the
-- natural record ended). tau_y3 is the fire's partially pooled threshold for
-- the bin holding year 3. Fire acres come from raw_fires_table, because
-- stg_fires doesn't carry them. owner_group and is_forest_service come from
-- the public land ownership layer (stg_points; added after the review of the
-- built data). Private land was removed in forest fires only (at sampling), so private points remain in
-- shrubland fires, and in forest fires only on non-profit conservancy land.
--
-- rain_y12_pct: mean rain as a percent of the 1991 to 2020 normal over the
-- two water years (October to September, named by the year they end) that
-- end with post-fire summers 1 and 2. NULL unless both water years exist.
CREATE OR REPLACE TABLE mart_point_recovery AS
WITH ri AS (
    SELECT point_id,
           any_value(ri_nbr)  FILTER (WHERE rel_year = 1) AS ri_y1_nbr,
           any_value(ri_nbr)  FILTER (WHERE rel_year = 3) AS ri_y3_nbr,
           any_value(ri_nbr)  FILTER (WHERE rel_year = 5) AS ri_y5_nbr,
           any_value(ri_ndvi) FILTER (WHERE rel_year = 1) AS ri_y1_ndvi,
           any_value(ri_ndvi) FILTER (WHERE rel_year = 3) AS ri_y3_ndvi,
           any_value(ri_ndvi) FILTER (WHERE rel_year = 5) AS ri_y5_ndvi
    FROM int_point_year_ri
    WHERE NOT is_control AND rel_year IN (1, 3, 5)
    GROUP BY point_id
),
tau_y3 AS (
    SELECT t.event_id,
           any_value(t.tau_pooled) FILTER (WHERE t.idx = 'nbr')  AS tau_y3_nbr,
           any_value(t.tau_pooled) FILTER (WHERE t.idx = 'ndvi') AS tau_y3_ndvi
    FROM int_thresholds_binned AS t
    JOIN int_year_bins AS b USING (bin)
    WHERE 3 >= b.rel_year_lo AND (b.rel_year_hi IS NULL OR 3 <= b.rel_year_hi)
    GROUP BY t.event_id
),
rec AS (
    SELECT point_id,
           any_value(recovered)           FILTER (WHERE idx = 'nbr')  AS recovered_nbr,
           any_value(recovery_lower)      FILTER (WHERE idx = 'nbr')  AS recovery_lower_nbr,
           any_value(recovery_upper)      FILTER (WHERE idx = 'nbr')  AS recovery_upper_nbr,
           any_value(censor_year)         FILTER (WHERE idx = 'nbr')  AS censor_year_nbr,
           any_value(censor_reason)       FILTER (WHERE idx = 'nbr')  AS censor_reason_nbr,
           any_value(year15_status)       FILTER (WHERE idx = 'nbr')  AS year15_status_nbr,
           any_value(still_not_recovered) FILTER (WHERE idx = 'nbr')  AS still_not_recovered_nbr,
           any_value(recovered)           FILTER (WHERE idx = 'ndvi') AS recovered_ndvi,
           any_value(recovery_lower)      FILTER (WHERE idx = 'ndvi') AS recovery_lower_ndvi,
           any_value(recovery_upper)      FILTER (WHERE idx = 'ndvi') AS recovery_upper_ndvi,
           any_value(censor_year)         FILTER (WHERE idx = 'ndvi') AS censor_year_ndvi,
           any_value(censor_reason)       FILTER (WHERE idx = 'ndvi') AS censor_reason_ndvi,
           any_value(year15_status)       FILTER (WHERE idx = 'ndvi') AS year15_status_ndvi,
           any_value(still_not_recovered) FILTER (WHERE idx = 'ndvi') AS still_not_recovered_ndvi
    FROM int_recovery
    GROUP BY point_id
),
rain AS (
    SELECT y.event_id,
           CASE WHEN count(w.rain_pct_normal) = 2 THEN avg(w.rain_pct_normal) END
               AS rain_y12_pct
    FROM (SELECT DISTINCT p.event_id, s.summer_year
          FROM stg_point_summer AS s
          JOIN stg_points AS p USING (point_id)
          WHERE s.rel_year IN (1, 2)) AS y
    LEFT JOIN stg_weather_water_year AS w
           ON w.event_id = y.event_id AND w.water_year = y.summer_year
    GROUP BY y.event_id
)
SELECT
    p.point_id,
    p.event_id,
    p.fire_name,
    f.cluster_id,
    p.fire_group,
    p.veg_group,
    p.severity_class,
    p.severity_label,
    p.area_weight,
    p.elevation_m,
    p.slope_deg,
    p.northness,
    p.dist_to_edge_m,
    k.baseline_nbr,
    k.baseline_ndvi,
    p.park_or_wilderness,
    p.owner_group,
    p.is_forest_service,
    a.acres AS fire_acres,
    rain.rain_y12_pct,
    ri.ri_y1_nbr, ri.ri_y3_nbr, ri.ri_y5_nbr, t.tau_y3_nbr,
    rec.recovered_nbr, rec.recovery_lower_nbr, rec.recovery_upper_nbr,
    rec.censor_year_nbr, rec.censor_reason_nbr, rec.year15_status_nbr,
    rec.still_not_recovered_nbr,
    ri.ri_y1_ndvi, ri.ri_y3_ndvi, ri.ri_y5_ndvi, t.tau_y3_ndvi,
    rec.recovered_ndvi, rec.recovery_lower_ndvi, rec.recovery_upper_ndvi,
    rec.censor_year_ndvi, rec.censor_reason_ndvi, rec.year15_status_ndvi,
    rec.still_not_recovered_ndvi,
    d.first_disturbance_year
FROM stg_points AS p
JOIN stg_point_screen AS k USING (point_id)
JOIN stg_fires AS f USING (event_id)
LEFT JOIN raw_fires_table AS a USING (event_id)
LEFT JOIN rain USING (event_id)
LEFT JOIN ri USING (point_id)
LEFT JOIN tau_y3 AS t USING (event_id)
LEFT JOIN rec USING (point_id)
LEFT JOIN int_disturbance_flags AS d USING (point_id)
WHERE k.keep AND NOT p.is_control
ORDER BY p.event_id, p.point_id;

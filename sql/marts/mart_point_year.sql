-- One row per kept point (burned and control) per summer in the pre-trend,
-- baseline and post-fire periods (the periods in int_point_year_ri), gap and
-- unnatural summers included. Those carry valid / is_natural = false and no
-- RI, above flag or change. The pre-trend test (analysis/pretrend.py) reads
-- the pre-fire summers from int_point_year_ri, not from this mart.
--
-- bin, tau_* and above_* exist for post-fire summers only: each summer's
-- partially pooled threshold for its years-since-fire bin, and whether an
-- observed summer is at or above it (from sql/rules/recovery.sql).
-- ri_nbr_change is the change from the previous observed summer, measured
-- before and after the fire separately (from sql/rules/disturbance.sql).
-- disturbance_flag is true from the point's first disturbance flag year on:
-- the summers the robustness rerun treats as censored. Nothing here is
-- censored on it. Staging has no 2012-only sensor flag, so none is carried.
CREATE OR REPLACE TABLE mart_point_year AS
SELECT
    s.point_id,
    p.event_id,
    p.is_control,
    s.summer_year,
    s.rel_year,
    s.period,
    s.valid,
    s.is_natural,
    s.sensor_era,
    r.ri_nbr,
    r.ri_ndvi,
    jn.bin,
    jn.tau   AS tau_nbr,
    jn.above AS above_nbr,
    jd.tau   AS tau_ndvi,
    jd.above AS above_ndvi,
    c.ri_nbr_change,
    d.first_disturbance_year,
    coalesce(s.rel_year >= d.first_disturbance_year, false) AS disturbance_flag
FROM stg_point_summer AS s
JOIN stg_points AS p USING (point_id)
JOIN stg_point_screen AS k USING (point_id)
LEFT JOIN int_point_year_ri AS r USING (point_id, summer_year)
LEFT JOIN int_point_year_judged AS jn
       ON jn.point_id = s.point_id AND jn.rel_year = s.rel_year AND jn.idx = 'nbr'
LEFT JOIN int_point_year_judged AS jd
       ON jd.point_id = s.point_id AND jd.rel_year = s.rel_year AND jd.idx = 'ndvi'
LEFT JOIN int_ri_nbr_change AS c
       ON c.point_id = s.point_id AND c.rel_year = s.rel_year
LEFT JOIN int_disturbance_flags AS d
       ON d.point_id = s.point_id
WHERE k.keep
  AND s.period IN ('pretrend', 'baseline', 'post')
ORDER BY s.point_id, s.summer_year;

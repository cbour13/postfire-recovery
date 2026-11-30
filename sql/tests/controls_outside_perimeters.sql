-- Controls and the 36 burned perimeters from the sampling step (sampling_areas.gpkg,
-- layer perimeter, EPSG:3310; points are longitude / latitude, EPSG:4326).
-- Overlapping study fires are expected (the sampling step reported 9 pairs and
-- changed no geometry), so this checks what the design guarantees (decided before any analysis result).
-- Returns a row for a control (kept or dropped) that lies inside or on the
-- edge of:
--   own_perimeter       its own fire's perimeter;
--   burned_in_window    another study fire that burned in the window from
--                       10 years before ignition to the May 31 after it (the
--                       control ring rule of the sampling step);
--   still_natural       a later study fire, while its natural record runs past
--                       the summer that fire ends it under the censoring date
--                       rule of sql/staging/stg_points.sql
--                       (on or before August 31 of Y: after summer Y - 1;
--                       later in Y: after summer Y).
-- The path is relative to the project root; run_sql.py runs from there.
LOAD spatial;
WITH perimeters AS (
    SELECT g.event_id, g.fire_name, g.geom, f.ignition_date
    FROM ST_Read('data/interim/sampling_areas.gpkg', layer = 'perimeter') AS g
    JOIN stg_fires AS f USING (event_id)
),
controls AS (
    SELECT point_id, event_id, ignition_date, last_natural_summer,
           CASE WHEN ignition_date <= make_date(year(ignition_date), 5, 31)
                THEN make_date(year(ignition_date), 5, 31)
                ELSE make_date(year(ignition_date) + 1, 5, 31)
           END AS window_end,
           ST_Transform(ST_Point(longitude, latitude), 'EPSG:4326', 'EPSG:3310',
                        always_xy := true) AS geom
    FROM stg_points
    WHERE is_control
),
hits AS (
    SELECT c.point_id, c.event_id AS control_of, c.ignition_date, c.window_end,
           c.last_natural_summer, g.event_id AS inside_perimeter_of, g.fire_name,
           g.ignition_date AS perimeter_ignition,
           year(g.ignition_date)
               - CASE WHEN g.ignition_date <= make_date(year(g.ignition_date), 8, 31)
                      THEN 1 ELSE 0 END AS last_summer_allowed
    FROM controls AS c
    JOIN perimeters AS g ON ST_Intersects(g.geom, c.geom)
)
SELECT CASE WHEN inside_perimeter_of = control_of THEN 'own_perimeter'
            WHEN perimeter_ignition <= window_end THEN 'burned_in_window'
            ELSE 'still_natural'
       END AS problem,
       point_id, control_of, inside_perimeter_of, fire_name, perimeter_ignition,
       last_natural_summer
FROM hits
WHERE inside_perimeter_of = control_of
   OR (perimeter_ignition >= ignition_date - INTERVAL 10 YEAR AND perimeter_ignition <= window_end)
   OR (perimeter_ignition > window_end AND last_natural_summer > last_summer_allowed);

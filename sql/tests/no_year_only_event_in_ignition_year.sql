-- No point has a reburn or management event known only by its year (no date)
-- in its fire's ignition year: such an event could fall before or after the
-- ignition, and no rule decides which (checked in the review of the built data; no rule was set).
SELECT p.point_id, p.event_id, f.ignition_year, 'reburn' AS event, p.reburn_year AS event_year
FROM stg_points AS p
JOIN stg_fires AS f USING (event_id)
WHERE p.reburn_date IS NULL AND p.reburn_year = f.ignition_year
UNION ALL
SELECT p.point_id, p.event_id, f.ignition_year, 'management', p.mgmt_year
FROM stg_points AS p
JOIN stg_fires AS f USING (event_id)
WHERE p.mgmt_date IS NULL AND p.mgmt_year = f.ignition_year;

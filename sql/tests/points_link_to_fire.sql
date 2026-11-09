-- Every point (burned and control) belongs to one of the fires in stg_fires.
SELECT p.point_id, p.event_id
FROM stg_points AS p
LEFT JOIN stg_fires AS f USING (event_id)
WHERE f.event_id IS NULL;

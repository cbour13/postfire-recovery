-- Every kept burned point has an area weight above 0.
SELECT point_id, event_id, severity_class, area_weight
FROM mart_point_recovery
WHERE area_weight IS NULL OR area_weight <= 0;

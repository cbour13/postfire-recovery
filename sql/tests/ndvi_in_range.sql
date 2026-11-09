-- NDVI is between -1 and 1 in every summer composite.
SELECT point_id, summer_year, ndvi
FROM stg_point_summer
WHERE ndvi < -1 OR ndvi > 1;

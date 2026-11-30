-- NBR, raw and harmonized, stays in -1 to 1 (added after an audit of the code: there
-- was a range test for NDVI only). Returns the point-summers outside it.
SELECT point_id, summer_year, nbr, nbr_raw
FROM stg_point_summer
WHERE nbr < -1 OR nbr > 1 OR nbr_raw < -1 OR nbr_raw > 1;

-- A recovery interval has lower <= upper, and every recovered point has both ends.
SELECT point_id, 'nbr' AS idx, recovery_lower_nbr AS lower, recovery_upper_nbr AS upper
FROM mart_point_recovery
WHERE recovery_lower_nbr > recovery_upper_nbr
   OR (recovered_nbr AND (recovery_lower_nbr IS NULL OR recovery_upper_nbr IS NULL))
UNION ALL
SELECT point_id, 'ndvi', recovery_lower_ndvi, recovery_upper_ndvi
FROM mart_point_recovery
WHERE recovery_lower_ndvi > recovery_upper_ndvi
   OR (recovered_ndvi AND (recovery_lower_ndvi IS NULL OR recovery_upper_ndvi IS NULL));

-- Recovered points have no censor year or reason. Unrecovered points have
-- both, and the reason is reburn, management, gap or end_of_data.
SELECT point_id, 'nbr' AS idx, recovered_nbr AS recovered, censor_year_nbr AS censor_year,
       censor_reason_nbr AS censor_reason
FROM mart_point_recovery
WHERE recovered_nbr IS NULL
   OR (recovered_nbr AND (censor_year_nbr IS NOT NULL OR censor_reason_nbr IS NOT NULL))
   OR (NOT recovered_nbr AND (censor_year_nbr IS NULL OR censor_reason_nbr IS NULL
       OR censor_reason_nbr NOT IN ('reburn', 'management', 'gap', 'end_of_data')))
UNION ALL
SELECT point_id, 'ndvi', recovered_ndvi, censor_year_ndvi, censor_reason_ndvi
FROM mart_point_recovery
WHERE recovered_ndvi IS NULL
   OR (recovered_ndvi AND (censor_year_ndvi IS NOT NULL OR censor_reason_ndvi IS NOT NULL))
   OR (NOT recovered_ndvi AND (censor_year_ndvi IS NULL OR censor_reason_ndvi IS NULL
       OR censor_reason_ndvi NOT IN ('reburn', 'management', 'gap', 'end_of_data')));

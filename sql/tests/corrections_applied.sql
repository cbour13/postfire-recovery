-- The corrected columns of stg_point_summer (section 5.5 of the amendment to
-- my written plan for the second round of analysis, kept outside the
-- repository).
-- raw_nbr_calibration and raw_correction_switches hold one row each; nbr_raw
-- and ndvi_stored are raw_point_summer's values; nbr_indexmap is the index-level
-- line on nbr_raw through last_summer; nbr_bandmap is the band correction's
-- value and ndvi_bandmap that value clipped to -1 to 1 (the clip rule of
-- sql/staging/stg_point_summer.sql); when the band correction is in use its values are present exactly
-- where the stored ones are; and nbr and ndvi are
-- what the switches say, for the fires in groups (NULL: every fire), the
-- stored values otherwise. Returns the rows that break any of this.
WITH cal AS (SELECT * FROM raw_nbr_calibration),
     sw AS (SELECT * FROM raw_correction_switches),
     n AS (SELECT (SELECT count(*) FROM cal) AS cal_rows, (SELECT count(*) FROM sw) AS sw_rows)
SELECT 'raw_nbr_calibration or raw_correction_switches does not hold one row' AS problem,
       NULL AS point_id, NULL AS summer_year
FROM n WHERE cal_rows <> 1 OR sw_rows <> 1
UNION ALL
SELECT 'nbr_raw or ndvi_stored differs from raw_point_summer', s.point_id, s.summer_year
FROM stg_point_summer AS s
JOIN raw_point_summer AS r USING (point_id, summer_year)
WHERE s.nbr_raw IS DISTINCT FROM r.nbr OR s.ndvi_stored IS DISTINCT FROM r.ndvi
UNION ALL
SELECT 'nbr_indexmap is not the line on nbr_raw', s.point_id, s.summer_year
FROM stg_point_summer AS s
CROSS JOIN cal
WHERE (s.nbr_indexmap IS NULL) <> (s.nbr_raw IS NULL)
   OR abs(s.nbr_indexmap - CASE WHEN cal.switch_on AND s.summer_year <= cal.last_summer
                                THEN cal.intercept + cal.slope * s.nbr_raw
                                ELSE s.nbr_raw END) > 1e-12
UNION ALL
SELECT 'nbr_bandmap is not the corrected value', s.point_id, s.summer_year
FROM stg_point_summer AS s
LEFT JOIN raw_point_summer_corrected AS c ON c.point_id = s.point_id AND c.summer_year = s.summer_year
WHERE s.nbr_bandmap IS DISTINCT FROM c.nbr_bandmap
UNION ALL
SELECT 'ndvi_bandmap is not the corrected value clipped to -1 to 1', s.point_id, s.summer_year
FROM stg_point_summer AS s
LEFT JOIN raw_point_summer_corrected AS c ON c.point_id = s.point_id AND c.summer_year = s.summer_year
WHERE s.ndvi_bandmap IS DISTINCT FROM CASE WHEN c.ndvi_bandmap >  1 THEN  1.0
                                           WHEN c.ndvi_bandmap < -1 THEN -1.0
                                           ELSE c.ndvi_bandmap END
UNION ALL
SELECT 'band-corrected value missing where the stored one is present', s.point_id, s.summer_year
FROM stg_point_summer AS s
CROSS JOIN sw
WHERE (sw.nbr_correction = 'bandmap' AND (s.nbr_bandmap IS NULL) <> (s.nbr_raw IS NULL))
   OR (sw.ndvi = 'corrected' AND (s.ndvi_bandmap IS NULL) <> (s.ndvi_stored IS NULL))
UNION ALL
SELECT 'nbr is not what the switches say', s.point_id, s.summer_year
FROM stg_point_summer AS s
JOIN stg_points AS p USING (point_id)
CROSS JOIN sw
WHERE s.nbr IS DISTINCT FROM
      CASE WHEN sw.nbr_correction = 'bandmap'  AND (sw.groups IS NULL OR list_contains(sw.groups, p.veg_group)) THEN s.nbr_bandmap
           WHEN sw.nbr_correction = 'indexmap' AND (sw.groups IS NULL OR list_contains(sw.groups, p.veg_group)) THEN s.nbr_indexmap
           ELSE s.nbr_raw END
UNION ALL
SELECT 'ndvi is not what the switches say', s.point_id, s.summer_year
FROM stg_point_summer AS s
JOIN stg_points AS p USING (point_id)
CROSS JOIN sw
WHERE s.ndvi IS DISTINCT FROM
      CASE WHEN sw.ndvi = 'corrected' AND (sw.groups IS NULL OR list_contains(sw.groups, p.veg_group)) THEN s.ndvi_bandmap
           ELSE s.ndvi_stored END

-- NBR harmonization (decided Nov 10). raw_nbr_calibration holds exactly one
-- row; stg_point_summer keeps raw_point_summer's NBR in nbr_raw; and nbr is
-- intercept + slope x nbr_raw for summers through last_summer when the switch
-- is on and the fire's vegetation group is one the map applies to
-- (map_groups; NULL means every group), nbr_raw otherwise. Returns the rows
-- that break any of this.
WITH cal AS (SELECT * FROM raw_nbr_calibration),
     n AS (SELECT count(*) AS calibration_rows FROM cal)
SELECT 'raw_nbr_calibration does not hold one row' AS problem,
       NULL AS point_id, NULL AS summer_year
FROM n WHERE calibration_rows <> 1
UNION ALL
SELECT 'nbr_raw differs from raw_point_summer', s.point_id, s.summer_year
FROM stg_point_summer AS s
JOIN raw_point_summer AS r USING (point_id, summer_year)
WHERE s.nbr_raw IS DISTINCT FROM r.nbr
UNION ALL
SELECT 'nbr is not what the switch says', s.point_id, s.summer_year
FROM stg_point_summer AS s
JOIN stg_points AS p USING (point_id)
CROSS JOIN cal
WHERE (s.nbr IS NULL) <> (s.nbr_raw IS NULL)
   OR abs(s.nbr - CASE WHEN cal.switch_on AND s.summer_year <= cal.last_summer
                            AND (cal.map_groups IS NULL OR list_contains(cal.map_groups, p.veg_group))
                       THEN cal.intercept + cal.slope * s.nbr_raw
                       ELSE s.nbr_raw END) > 1e-12

-- Point-year keys are unique: one row per point and summer in the point-year
-- tables (int_point_year_ri and mart_point_year), and one per point, index
-- and summer in int_point_year_judged.
SELECT 'mart_point_year' AS tbl, point_id, summer_year AS year, NULL AS idx, count(*) AS n
FROM mart_point_year GROUP BY point_id, summer_year HAVING count(*) > 1
UNION ALL
SELECT 'int_point_year_ri', point_id, summer_year, NULL, count(*)
FROM int_point_year_ri GROUP BY point_id, summer_year HAVING count(*) > 1
UNION ALL
SELECT 'int_point_year_judged', point_id, rel_year, idx, count(*)
FROM int_point_year_judged GROUP BY point_id, idx, rel_year HAVING count(*) > 1;

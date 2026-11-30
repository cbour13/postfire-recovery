-- Every point has exactly one row in raw_point_ownership (added after the review of the built
-- data), every
-- row there belongs to a point, and owner_group is one of the four groups.
SELECT 'not_one_row' AS problem, p.point_id, count(o.point_id) AS ownership_rows,
       NULL AS owner_group
FROM raw_points AS p
LEFT JOIN raw_point_ownership AS o USING (point_id)
GROUP BY p.point_id
HAVING count(o.point_id) <> 1
UNION ALL
SELECT 'not_a_point', o.point_id, NULL, o.owner_group
FROM raw_point_ownership AS o
ANTI JOIN raw_points AS p USING (point_id)
UNION ALL
SELECT 'unknown_owner_group', o.point_id, NULL, o.owner_group
FROM raw_point_ownership AS o
WHERE o.owner_group IS NULL
   OR o.owner_group NOT IN ('forest_service', 'other_federal', 'state_local', 'private');

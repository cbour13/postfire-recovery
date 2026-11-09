-- Every kept point has exactly 3 valid baseline summers (years -3, -2, -1).
SELECT k.point_id,
       count(*) FILTER (WHERE s.period = 'baseline' AND s.valid) AS n_valid_baseline
FROM stg_point_screen AS k
LEFT JOIN stg_point_summer AS s USING (point_id)
WHERE k.keep
GROUP BY k.point_id
HAVING count(*) FILTER (WHERE s.period = 'baseline' AND s.valid) <> 3;

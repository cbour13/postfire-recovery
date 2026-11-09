-- Every fire, index and years-since-fire bin that a kept burned point's
-- observed post-fire summer falls in has a threshold in int_thresholds_binned.
SELECT DISTINCT j.event_id, j.idx, j.bin
FROM int_point_year_judged AS j
JOIN stg_points AS p USING (point_id)
LEFT JOIN int_thresholds_binned AS t
       ON t.event_id = j.event_id AND t.idx = j.idx AND t.bin = j.bin
WHERE NOT p.is_control AND j.observed AND t.tau_pooled IS NULL;

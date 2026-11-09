-- Every observed (valid, natural) post-fire summer of a kept point can be
-- judged by the recovery rule: it has a recovery index and a threshold.
SELECT j.point_id, j.idx, j.rel_year, j.bin, j.tau
FROM int_point_year_judged AS j
WHERE j.observed AND j.above IS NULL;

-- The 2-summer recovery rule (decided Nov 8). This file is the only copy of
-- the rule: sql/recovery_models.py runs it on the warehouse, and
-- tests/test_partc_recovery.py runs it on made-up tables.
--
-- It reads four relations, which the caller creates first:
--   rec_summers(point_id, event_id, idx, rel_year, valid, is_natural, ri)
--       post-fire summers (rel_year >= 1), one row per point, index and summer
--   rec_points(point_id, event_id, fire_group, natural_end_reason)
--       the points to judge; natural_end_reason is stg_points.censor_reason
--   rec_thresholds(event_id, idx, bin, tau)
--   rec_bins(bin, rel_year_lo, rel_year_hi)   rel_year_hi NULL means no upper end
-- and creates two temp views:
--   rec_judged  each summer with its bin, threshold, observed and above flags
--   rec_result  one row per point in rec_points and index: the recovery outcome


-- Observed means valid (at least 3 clear scenes) and natural. Each summer is
-- judged against the threshold of its own years-since-fire bin; only observed
-- summers get an above flag.
CREATE OR REPLACE TEMP VIEW rec_judged AS
SELECT s.point_id, s.event_id, s.idx, s.rel_year, b.bin, t.tau,
       s.valid AND s.is_natural AS observed,
       CASE WHEN s.valid AND s.is_natural THEN s.ri >= t.tau END AS above
FROM rec_summers AS s
LEFT JOIN rec_bins AS b
       ON s.rel_year >= b.rel_year_lo
      AND (b.rel_year_hi IS NULL OR s.rel_year <= b.rel_year_hi)
LEFT JOIN rec_thresholds AS t
       ON t.event_id = s.event_id AND t.idx = s.idx AND t.bin = b.bin
WHERE s.rel_year >= 1;


-- Observed summers only, so LAG and LEAD step over gaps: prev_observed_year is
-- the observed summer before this one, next_above is whether the next observed
-- summer is at or above its threshold (NULL for the last observed summer).
CREATE OR REPLACE TEMP VIEW rec_observed AS
SELECT point_id, idx, rel_year, above,
       lag(rel_year) OVER w AS prev_observed_year,
       lead(above) OVER w AS next_above
FROM rec_judged
WHERE observed
WINDOW w AS (PARTITION BY point_id, idx ORDER BY rel_year);


CREATE OR REPLACE TEMP VIEW rec_result AS
WITH units AS (
    SELECT p.point_id, p.fire_group, p.natural_end_reason, i.idx
    FROM rec_points AS p
    CROSS JOIN (SELECT DISTINCT idx FROM rec_thresholds) AS i
),
-- Recovery year: the first observed summer at or above its threshold whose
-- next observed summer is too. A later drop doesn't undo it (first passage).
-- It could have happened as early as the summer after the previous observed
-- one; with no observed summer before it, as early as year 1.
first_pass AS (
    SELECT point_id, idx,
           coalesce(prev_observed_year, 0) + 1 AS recovery_lower,
           rel_year AS recovery_upper
    FROM rec_observed
    WHERE above AND next_above
    QUALIFY row_number() OVER (PARTITION BY point_id, idx ORDER BY rel_year) = 1
),
-- Recovery is ruled out in an observed summer that is below its threshold, or
-- whose next observed summer is below. The last observed summer, if above,
-- is not ruled out: its second summer isn't seen.
ruled_out AS (
    SELECT point_id, idx, max(rel_year) AS last_ruled_out
    FROM rec_observed
    WHERE NOT above OR NOT next_above
    GROUP BY point_id, idx
),
-- Did the natural record end inside the data? If no summer is unnatural, the
-- data ended first, whatever stg_points records for later.
natural_end AS (
    SELECT point_id, bool_or(NOT is_natural) AS ended
    FROM rec_summers
    WHERE rel_year >= 1
    GROUP BY point_id
),
outcome AS (
    SELECT u.point_id, u.idx, u.fire_group,
           f.recovery_upper IS NOT NULL AS recovered,
           f.recovery_lower, f.recovery_upper,
           CASE WHEN f.recovery_upper IS NULL THEN coalesce(r.last_ruled_out, 0) END
               AS censor_year,
           CASE WHEN f.recovery_upper IS NULL THEN
                CASE WHEN coalesce(e.ended, false) THEN u.natural_end_reason
                     ELSE 'end_of_data' END
           END AS censor_reason
    FROM units AS u
    LEFT JOIN first_pass AS f USING (point_id, idx)
    LEFT JOIN ruled_out AS r USING (point_id, idx)
    LEFT JOIN natural_end AS e USING (point_id)
)
SELECT point_id, idx, recovered, recovery_lower, recovery_upper, censor_year, censor_reason,
       -- 1: not recovered and the record runs to the end of the data;
       -- 0: recovered; NULL: censored earlier by reburn or management.
       CASE WHEN recovered THEN 0
            WHEN censor_reason = 'end_of_data' THEN 1
       END AS still_not_recovered,
       -- Every recent-fire point is too recent (decided Nov 8). A recovery
       -- interval that includes year 15 but ends after it spans 15.
       CASE WHEN fire_group = 'recent' THEN 'too_recent'
            WHEN recovery_upper <= 15 THEN 'recovered_by_15'
            WHEN recovery_lower <= 15 THEN 'spans_15'
            WHEN recovered THEN 'not_recovered_by_15'
            WHEN censor_year >= 15 THEN 'not_recovered_by_15'
            ELSE 'censored_before_15'
       END AS year15_status
FROM outcome;

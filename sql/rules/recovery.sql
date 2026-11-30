-- The 2-summer recovery rule (decided before any analysis result; stricter gap rule set after the
-- review of the built data). This file is the only copy of the rule: sql/recovery_models.py runs
-- it on the warehouse, and tests/test_recovery_rule.py runs it on made-up tables.
--
-- It reads four relations, which the caller creates first:
--   rec_summers(point_id, event_id, idx, rel_year, valid, is_natural, ri)
--       post-fire summers (rel_year >= 1), one row per point, index and summer
--   rec_points(point_id, event_id, fire_group, natural_end_reason)
--       the points to judge; natural_end_reason is stg_points.censor_reason
--   rec_thresholds(event_id, idx, bin, tau)
--   rec_bins(bin, rel_year_lo, rel_year_hi)   rel_year_hi NULL means no upper end
-- and creates these temp views:
--   rec_judged    each summer with its bin, threshold, observed, gap and above flags
--   rec_observed  observed summers with the next observed summer's above flag
--   rec_natural   natural summers (observed and gaps): is recovery ruled out there
--   rec_result    one row per point in rec_points and index: the recovery outcome
--
-- References (docs/references_checked.md):
--   Martín-Ortiz, P., Iranzo, C., Borini Alves, D., Montorio, R., & Pérez-Cabello, F. (2026).
--     Effect of baseline definition on post-fire resilience metrics derived from Landsat time
--     series in Pinus halepensis. Remote Sensing, 18(9), 1352. https://doi.org/10.3390/rs18091352


-- Observed means valid (at least 3 clear scenes) and natural. Each summer is
-- judged against the threshold of its own years-since-fire bin; only observed
-- summers get an above flag.
CREATE OR REPLACE TEMP VIEW rec_judged AS
SELECT s.point_id, s.event_id, s.idx, s.rel_year, b.bin, t.tau,
       s.valid AND s.is_natural AS observed,
       -- A gap: inside the natural record, but fewer than 3 clear scenes.
       s.is_natural AND NOT s.valid AS gap,
       CASE WHEN s.valid AND s.is_natural THEN s.ri >= t.tau END AS above
FROM rec_summers AS s
LEFT JOIN rec_bins AS b
       ON s.rel_year >= b.rel_year_lo
      AND (b.rel_year_hi IS NULL OR s.rel_year <= b.rel_year_hi)
LEFT JOIN rec_thresholds AS t
       ON t.event_id = s.event_id AND t.idx = s.idx AND t.bin = b.bin
WHERE s.rel_year >= 1;


-- Observed summers only, so LEAD steps over gaps: next_above is whether the
-- next observed summer is at or above its threshold (NULL for the last
-- observed summer).
CREATE OR REPLACE TEMP VIEW rec_observed AS
SELECT point_id, idx, rel_year, above,
       lead(above) OVER w AS next_above
FROM rec_judged
WHERE observed
WINDOW w AS (PARTITION BY point_id, idx ORDER BY rel_year);


-- Natural summers only (observed and gaps), each with whether recovery is
-- ruled out in it (stricter gap rule, set after the review of the built data). next_above is
-- whether the next observed summer is at or above its threshold, looking past
-- gaps (only observed summers carry an above flag); NULL when no observed
-- summer follows in the natural record.
--   observed summer: ruled out when it is below, or next_above is false;
--   gap summer: ruled out only when next_above is false.
CREATE OR REPLACE TEMP VIEW rec_natural AS
WITH natural_summers AS (
    SELECT point_id, idx, rel_year, observed, gap, above,
           first_value(above IGNORE NULLS) OVER (
               PARTITION BY point_id, idx ORDER BY rel_year
               ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING) AS next_above
    FROM rec_judged
    WHERE observed OR gap
)
SELECT *,
       CASE WHEN observed THEN NOT above OR coalesce(NOT next_above, false)
            ELSE coalesce(NOT next_above, false)
       END AS ruled_out
FROM natural_summers;


CREATE OR REPLACE TEMP VIEW rec_result AS
WITH units AS (
    SELECT p.point_id, p.fire_group, p.natural_end_reason, i.idx
    FROM rec_points AS p
    CROSS JOIN (SELECT DISTINCT idx FROM rec_thresholds) AS i
),
-- Recovery year R: the first observed summer at or above its threshold whose
-- next observed summer is too. A later drop doesn't undo it (first passage).
first_pass AS (
    SELECT point_id, idx, rel_year AS recovery_year
    FROM rec_observed
    WHERE above AND next_above
    QUALIFY row_number() OVER (PARTITION BY point_id, idx ORDER BY rel_year) = 1
),
-- E: the earliest natural summer (observed or gap) where recovery is not
-- ruled out, and whether it is a gap. last_natural is the last natural
-- summer, where a point with no such E is censored.
earliest AS (
    SELECT point_id, idx,
           min(rel_year) FILTER (WHERE NOT ruled_out) AS earliest_open,
           arg_min(gap, rel_year) FILTER (WHERE NOT ruled_out) AS earliest_open_is_gap,
           max(rel_year) AS last_natural
    FROM rec_natural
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
-- Recovered: the interval [E, R] (R is never ruled out, so E <= R).
-- Not recovered: censored at E - 1, reason gap when E is a gap summer, else
-- whatever ended the natural record, else end_of_data. With no E, censored
-- at the last natural summer (0 when there is none).
outcome AS (
    SELECT u.point_id, u.idx, u.fire_group,
           f.recovery_year IS NOT NULL AS recovered,
           CASE WHEN f.recovery_year IS NOT NULL THEN e.earliest_open END AS recovery_lower,
           f.recovery_year AS recovery_upper,
           CASE WHEN f.recovery_year IS NULL
                THEN coalesce(e.earliest_open - 1, e.last_natural, 0) END AS censor_year,
           CASE WHEN f.recovery_year IS NULL THEN
                CASE WHEN e.earliest_open_is_gap THEN 'gap'
                     WHEN coalesce(n.ended, false) THEN u.natural_end_reason
                     ELSE 'end_of_data' END
           END AS censor_reason
    FROM units AS u
    LEFT JOIN first_pass AS f USING (point_id, idx)
    LEFT JOIN earliest AS e USING (point_id, idx)
    LEFT JOIN natural_end AS n USING (point_id)
)
SELECT point_id, idx, recovered, recovery_lower, recovery_upper, censor_year, censor_reason,
       -- 1: not recovered and the record runs to the end of the data;
       -- 0: recovered; NULL: censored earlier by reburn, management or a gap
       -- (recovery may have happened in the gap summer; decided after the
       -- review of the built data).
       CASE WHEN recovered THEN 0
            WHEN censor_reason = 'end_of_data' THEN 1
       END AS still_not_recovered,
       -- Every recent-fire point is too recent (decided before any analysis result). A recovery
       -- interval [E, R] with E <= 15 < R spans 15. censored_before_15 covers
       -- reburn, management and gap (and, rarely, end_of_data when the last
       -- observed summer comes before 15).
       CASE WHEN fire_group = 'recent' THEN 'too_recent'
            WHEN recovery_upper <= 15 THEN 'recovered_by_15'
            WHEN recovery_lower <= 15 THEN 'spans_15'
            WHEN recovered THEN 'not_recovered_by_15'
            WHEN censor_year >= 15 THEN 'not_recovered_by_15'
            ELSE 'censored_before_15'
       END AS year15_status
FROM outcome;

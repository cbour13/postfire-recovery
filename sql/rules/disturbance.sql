-- Disturbance flags neither perimeter set maps (robustness input only;
-- decided before any analysis result). This file is the only copy of the rule:
-- sql/recovery_models.py runs it on the warehouse, and
-- tests/test_disturbance_flags.py runs it on made-up tables.
--
-- It reads two relations, which the caller creates first:
--   dist_summers(point_id, event_id, rel_year, valid, is_natural, ri)
--       NBR recovery index, any summers before or after the fire
--   dist_trend(event_id, rel_year, trend)    the fire's NBR control trend
-- and creates two temp views:
--   dist_change  each observed summer's change in RI and in the control trend
--                from the previous observed summer
--   dist_result  one row per point: the first flag year (NULL if none)


-- Observed (valid and natural) summers only, so changes step over gaps.
-- Partitioning on rel_year >= 1 measures changes before and after the fire
-- separately: the first post-fire summer has no change (decided before any analysis result).
CREATE OR REPLACE TEMP VIEW dist_change AS
SELECT s.point_id, s.rel_year, s.ri,
       s.ri - lag(s.ri) OVER w AS ri_change,
       t.trend - lag(t.trend) OVER w AS trend_change,
       lag(s.ri) OVER w AS prev_ri,
       lead(s.ri) OVER w AS next_ri
FROM dist_summers AS s
LEFT JOIN dist_trend AS t USING (event_id, rel_year)
WHERE s.valid AND s.is_natural
WINDOW w AS (PARTITION BY s.point_id, s.rel_year >= 1 ORDER BY s.rel_year);


-- Flag a summer after year 2 when RI drops by at least 0.2 from the previous
-- observed summer, the next observed summer is still at least 0.2 below that
-- earlier level, and the control trend moves less than 0.05 between the same
-- two summers. The flag year is the summer of the drop; keep the first.
-- Boundaries compare with a 1e-9 tolerance (set after the review of the built
-- data), so float rounding
-- can't flip them: a drop or stay-down of exactly 0.2 counts (1.0 - 0.8 is
-- 0.19999999999999996 in floating point), and a trend change of exactly 0.05
-- is not less than 0.05 (0.85 - 0.80 is 0.04999999999999993).
CREATE OR REPLACE TEMP VIEW dist_result AS
SELECT point_id,
       min(rel_year) FILTER (WHERE rel_year > 2
                               AND prev_ri - ri >= 0.2 - 1e-9
                               AND prev_ri - next_ri >= 0.2 - 1e-9
                               AND abs(trend_change) < 0.05 - 1e-9) AS first_disturbance_year
FROM dist_change
GROUP BY point_id;

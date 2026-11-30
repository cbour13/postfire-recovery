-- One row per fire, for the dashboard.
--
-- DESCRIPTIVE ONLY. These are plain area-weighted summaries of the kept
-- burned points. The analysis scripts (analysis/) make the proper estimates
-- (censoring weights, interval-censored time to recovery, cluster bootstrap);
-- don't quote these numbers as results.
--
-- All recovery columns use NBR, the main index. Means and shares weight each
-- burned point by its area_weight.
--   mean_ri_y*_nbr: over points observed in that summer.
--   share_recovered_y5_nbr: recovered by year 5 (recovery_upper <= 5) among
--     points whose status at year 5 is known: it leaves out points
--     right-censored before year 5 and points whose recovery interval spans
--     year 5 (decided before any analysis result).
--   share_recovered_end_nbr: recovered among points not censored early by
--     reburn, management or a gap (still_not_recovered is 0 or 1).
--   share_censored_*_nbr: not recovered and right-censored by that reason
--     (reburn, management, gap), as a share of all kept burned points.
CREATE OR REPLACE TABLE mart_fire_summary AS
WITH counts AS (
    SELECT p.event_id,
           count(*) FILTER (WHERE NOT p.is_control) AS n_burned_kept,
           count(*) FILTER (WHERE p.is_control)     AS n_controls_kept
    FROM stg_points AS p
    JOIN stg_point_screen AS k USING (point_id)
    WHERE k.keep
    GROUP BY p.event_id
),
ess AS (
    SELECT event_id, any_value(effective_n) AS effective_controls
    FROM int_balance
    GROUP BY event_id
),
tau AS (
    SELECT event_id,
           any_value(tau_pooled) FILTER (WHERE bin = '1-5')   AS tau_nbr_1_5,
           any_value(tau_pooled) FILTER (WHERE bin = '6-10')  AS tau_nbr_6_10,
           any_value(tau_pooled) FILTER (WHERE bin = '11-15') AS tau_nbr_11_15,
           any_value(tau_pooled) FILTER (WHERE bin = '16+')   AS tau_nbr_16_plus
    FROM int_thresholds_binned
    WHERE idx = 'nbr'
    GROUP BY event_id
),
pts AS (
    SELECT *,
           (recovered_nbr AND (recovery_upper_nbr <= 5 OR recovery_lower_nbr > 5))
               OR (NOT recovered_nbr AND censor_year_nbr >= 5) AS known_at_y5
    FROM mart_point_recovery
),
summary AS (
    SELECT event_id,
           any_value(rain_y12_pct) AS rain_y12_pct,
           sum(area_weight * ri_y1_nbr) / sum(area_weight) FILTER (WHERE ri_y1_nbr IS NOT NULL)
               AS mean_ri_y1_nbr,
           sum(area_weight * ri_y3_nbr) / sum(area_weight) FILTER (WHERE ri_y3_nbr IS NOT NULL)
               AS mean_ri_y3_nbr,
           sum(area_weight * ri_y5_nbr) / sum(area_weight) FILTER (WHERE ri_y5_nbr IS NOT NULL)
               AS mean_ri_y5_nbr,
           sum(area_weight) FILTER (WHERE recovered_nbr AND recovery_upper_nbr <= 5)
               / sum(area_weight) FILTER (WHERE known_at_y5) AS share_recovered_y5_nbr,
           sum(area_weight) FILTER (WHERE still_not_recovered_nbr = 0)
               / sum(area_weight) FILTER (WHERE still_not_recovered_nbr IS NOT NULL)
               AS share_recovered_end_nbr,
           coalesce(sum(area_weight) FILTER (WHERE censor_reason_nbr = 'reburn'), 0)
               / sum(area_weight) AS share_censored_reburn_nbr,
           coalesce(sum(area_weight) FILTER (WHERE censor_reason_nbr = 'management'), 0)
               / sum(area_weight) AS share_censored_management_nbr,
           coalesce(sum(area_weight) FILTER (WHERE censor_reason_nbr = 'gap'), 0)
               / sum(area_weight) AS share_censored_gap_nbr
    FROM pts
    GROUP BY event_id
)
SELECT
    f.event_id,
    f.fire_name,
    f.ignition_date,
    a.acres,
    f.fire_group,
    f.veg_group,
    f.veg_type,
    f.cluster_id,
    c.n_burned_kept,
    c.n_controls_kept,
    e.effective_controls,
    t.tau_nbr_1_5,
    t.tau_nbr_6_10,
    t.tau_nbr_11_15,
    t.tau_nbr_16_plus,
    s.mean_ri_y1_nbr,
    s.mean_ri_y3_nbr,
    s.mean_ri_y5_nbr,
    s.share_recovered_y5_nbr,
    s.share_recovered_end_nbr,
    s.share_censored_reburn_nbr,
    s.share_censored_management_nbr,
    s.share_censored_gap_nbr,
    s.rain_y12_pct
FROM stg_fires AS f
LEFT JOIN raw_fires_table AS a USING (event_id)
LEFT JOIN counts AS c USING (event_id)
LEFT JOIN ess AS e USING (event_id)
LEFT JOIN tau AS t USING (event_id)
LEFT JOIN summary AS s USING (event_id)
ORDER BY f.fire_group, f.ignition_date;

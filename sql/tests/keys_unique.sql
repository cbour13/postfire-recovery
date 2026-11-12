-- Every table has one row per key (plan brief v13 audit, A11 and A12).
-- Returns the tables whose key repeats.
WITH checks AS (
    SELECT 'raw_points' AS table_name, count(*) - count(DISTINCT point_id) AS duplicate_rows FROM raw_points
    UNION ALL SELECT 'raw_point_summer', count(*) - count(DISTINCT struct_pack(point_id, summer_year)) FROM raw_point_summer
    UNION ALL SELECT 'raw_fires_list', count(*) - count(DISTINCT event_id) FROM raw_fires_list
    UNION ALL SELECT 'raw_fires_table', count(*) - count(DISTINCT event_id) FROM raw_fires_table
    UNION ALL SELECT 'raw_class_areas', count(*) - count(DISTINCT struct_pack(event_id, severity_class)) FROM raw_class_areas
    UNION ALL SELECT 'raw_facts_codes', count(*) - count(DISTINCT activity_code) FROM raw_facts_codes
    UNION ALL SELECT 'raw_sampling_area_summary', count(*) - count(DISTINCT event_id) FROM raw_sampling_area_summary
    UNION ALL SELECT 'raw_weather', count(*) - count(DISTINCT struct_pack(event_id, time)) FROM raw_weather
    UNION ALL SELECT 'raw_point_ownership', count(*) - count(DISTINCT point_id) FROM raw_point_ownership
    UNION ALL SELECT 'stg_fires', count(*) - count(DISTINCT event_id) FROM stg_fires
    UNION ALL SELECT 'stg_points', count(*) - count(DISTINCT point_id) FROM stg_points
    UNION ALL SELECT 'stg_point_screen', count(*) - count(DISTINCT point_id) FROM stg_point_screen
    UNION ALL SELECT 'stg_point_summer', count(*) - count(DISTINCT struct_pack(point_id, summer_year)) FROM stg_point_summer
    UNION ALL SELECT 'stg_weather_daily', count(*) - count(DISTINCT struct_pack(event_id, date)) FROM stg_weather_daily
    UNION ALL SELECT 'stg_weather_water_year', count(*) - count(DISTINCT struct_pack(event_id, water_year)) FROM stg_weather_water_year
    UNION ALL SELECT 'int_control_weights', count(*) - count(DISTINCT point_id) FROM int_control_weights
    UNION ALL SELECT 'int_balance', count(*) - count(DISTINCT struct_pack(event_id, covariate)) FROM int_balance
    UNION ALL SELECT 'int_control_trend', count(*) - count(DISTINCT struct_pack(event_id, idx, summer_year)) FROM int_control_trend
    UNION ALL SELECT 'int_block_size', count(*) - count(DISTINCT bin_lo_m) FROM int_block_size
    UNION ALL SELECT 'int_thresholds', count(*) - count(DISTINCT struct_pack(event_id, idx)) FROM int_thresholds
    UNION ALL SELECT 'int_year_bins', count(*) - count(DISTINCT bin) FROM int_year_bins
    UNION ALL SELECT 'int_thresholds_binned', count(*) - count(DISTINCT struct_pack(event_id, idx, bin)) FROM int_thresholds_binned
    UNION ALL SELECT 'int_point_year_ri', count(*) - count(DISTINCT struct_pack(point_id, summer_year)) FROM int_point_year_ri
    UNION ALL SELECT 'int_point_year_judged', count(*) - count(DISTINCT struct_pack(point_id, idx, rel_year)) FROM int_point_year_judged
    UNION ALL SELECT 'int_recovery', count(*) - count(DISTINCT struct_pack(point_id, idx)) FROM int_recovery
    UNION ALL SELECT 'int_recovery_single', count(*) - count(DISTINCT struct_pack(point_id, idx)) FROM int_recovery_single
    UNION ALL SELECT 'int_ri_nbr_change', count(*) - count(DISTINCT struct_pack(point_id, rel_year)) FROM int_ri_nbr_change
    UNION ALL SELECT 'int_disturbance_flags', count(*) - count(DISTINCT point_id) FROM int_disturbance_flags
    UNION ALL SELECT 'mart_point_year', count(*) - count(DISTINCT struct_pack(point_id, summer_year)) FROM mart_point_year
    UNION ALL SELECT 'mart_point_recovery', count(*) - count(DISTINCT point_id) FROM mart_point_recovery
    UNION ALL SELECT 'mart_fire_summary', count(*) - count(DISTINCT event_id) FROM mart_fire_summary
)
SELECT table_name, duplicate_rows FROM checks WHERE duplicate_rows > 0;

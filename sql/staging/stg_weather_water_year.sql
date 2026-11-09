-- One row per fire per water year. A water year runs October 1 to September
-- 30 and is named by the year it ends. Rain is also given as a percent of
-- that fire's mean water-year rain over 1991 to 2020 (the normal period).
CREATE OR REPLACE TABLE stg_weather_water_year AS
WITH wy AS (
    SELECT
        event_id,
        year(date) + CASE WHEN month(date) >= 10 THEN 1 ELSE 0 END AS water_year,
        sum(pr_mm)   AS rain_mm,
        avg(tmean_c) AS mean_temp_c
    FROM stg_weather_daily
    GROUP BY event_id, water_year
)
SELECT
    event_id,
    water_year,
    rain_mm,
    mean_temp_c,
    100 * rain_mm
        / avg(CASE WHEN water_year BETWEEN 1991 AND 2020 THEN rain_mm END)
              OVER (PARTITION BY event_id) AS rain_pct_normal
FROM wy
ORDER BY event_id, water_year;

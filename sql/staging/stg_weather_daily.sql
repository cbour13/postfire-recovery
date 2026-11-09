-- One row per fire per day of gridMET weather, in mm and deg C.
-- time is milliseconds since 1970; each gridMET day is stamped 06:00 UTC.
-- make_timestamp takes microseconds and returns a timestamp with no time
-- zone, so the date does not depend on the computer's time zone.
CREATE OR REPLACE TABLE stg_weather_daily AS
SELECT
    event_id,
    CAST(make_timestamp(time * 1000) AS DATE) AS date,
    pr                         AS pr_mm,
    tmmn - 273.15              AS tmin_c,
    tmmx - 273.15              AS tmax_c,
    (tmmn + tmmx) / 2 - 273.15 AS tmean_c
FROM raw_weather
ORDER BY event_id, date;

-- One row per fire, with its inference cluster.
-- Fires that burned into each other share a cluster (CARR + HIRZ + DELTA,
-- APPLE + EL DORADO); every other fire is its own cluster (33 in all).
CREATE OR REPLACE TABLE stg_fires AS
SELECT
    event_id,
    fire_name,
    CAST(ignition_date AS DATE) AS ignition_date,
    year(ignition_date)         AS ignition_year,
    fire_group,
    veg_group,
    veg_type,
    CASE
        WHEN fire_name IN ('CARR', 'HIRZ', 'DELTA') THEN 'CARR_HIRZ_DELTA'
        WHEN fire_name IN ('APPLE', 'EL DORADO')    THEN 'APPLE_ELDORADO'
        ELSE event_id
    END AS cluster_id
FROM raw_fires_table
ORDER BY event_id;

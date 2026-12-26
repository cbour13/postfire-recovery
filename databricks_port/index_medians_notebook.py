# Databricks notebook source
# MAGIC %md
# MAGIC # Summer medians per point, rebuilt in PySpark
# MAGIC
# MAGIC The local pipeline turns raw satellite readings into one summer median per point, summer and
# MAGIC satellite with a DuckDB query, `index_medians_sql()` in `extract/band_calibration.py`.
# MAGIC This notebook does the same calculation with the PySpark DataFrame API, saves it as a Delta
# MAGIC table, and compares every value with the DuckDB result.
# MAGIC
# MAGIC Before running: upload the files that `databricks_port/prepare_fires.py` writes to the volume below.
# MAGIC If your catalog is not called `workspace`, change it in the next cell and in the SQL cell.

# COMMAND ----------

import time

from pyspark.sql import functions as F

SCHEMA = "workspace.forest"
VOLUME = "/Volumes/workspace/forest/raw"
FIRES = ["CA4016112413420030904"]  # HONEYDEW

SATELLITES = ["L5", "L7", "L8", "L9"]
FIRST_SUMMER, LAST_SUMMER = 1995, 2026
MIN_CLEAR = 3        # clear readings a group needs, as in band_calibration.py
TOLERANCE = 1e-9     # largest difference from DuckDB that still passes

KEYS = ["point_id", "summer", "satellite"]
VALUES = ["red", "nir", "swir2", "nbr", "ndvi"]

checks = []


def check(name, passed, measured):
    checks.append((name, bool(passed), measured))
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {measured}")


print("Spark", spark.version, "| ANSI mode", spark.conf.get("spark.sql.ansi.enabled"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Input files
# MAGIC The row counts must match the ones counted on the local files.

# COMMAND ----------

expected = {
    row["file"]: int(row["rows"])
    for row in spark.read.option("header", True).csv(f"{VOLUME}/expected_rows.csv").collect()
}

for name in ["stg_points", "stg_fires"] + [f"scenes_{fire}" for fire in FIRES]:
    rows = spark.read.parquet(f"{VOLUME}/{name}.parquet").count()
    check(f"input rows, {name}", rows == expected[name], f"{rows:,} here, {expected[name]:,} locally")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. The calculation
# MAGIC * A reading is **clear** when NIR and SWIR2 are both zero or more. The bands, NBR and the clear
# MAGIC   count use only clear readings. NDVI uses every reading.
# MAGIC * `F.when(clear, x)` gives null for the other readings, and `median` skips nulls. This does the
# MAGIC   job of DuckDB's `FILTER (WHERE ...)`.
# MAGIC * `F.median` is exact. With an even count it averages the two middle values.
# MAGIC * Dividing by zero is an error in Spark's ANSI mode, but DuckDB returns infinity, or NaN for 0/0.
# MAGIC   `ratio` never divides by zero and returns what DuckDB returns.

# COMMAND ----------


def ratio(top, bottom):
    """top / bottom, with DuckDB's answers when bottom is zero.

    nullif turns a zero divisor into null, so Spark never divides by zero.
    Multiplying by infinity gives +inf, -inf, or NaN when top is zero too.
    """
    return F.when(bottom == 0, top * F.lit(float("inf"))).otherwise(top / F.nullif(bottom, F.lit(0.0)))


def index_medians(scenes):
    """index_medians_sql() as DataFrame steps: filter, group, medians, drop small groups."""
    red, nir, swir2 = F.col("red"), F.col("nir"), F.col("swir2")
    clear = (nir >= 0) & (swir2 >= 0)
    return (
        scenes
        .where(F.col("satellite").isin(SATELLITES) & F.col("summer").between(FIRST_SUMMER, LAST_SUMMER))
        # event_id is only carried along: every point belongs to one fire.
        .groupBy("event_id", *KEYS)
        .agg(
            F.count(F.when(clear, 1)).alias("clear"),
            F.median(F.when(clear, red)).alias("red"),
            F.median(F.when(clear, nir)).alias("nir"),
            F.median(F.when(clear, swir2)).alias("swir2"),
            F.median(F.when(clear, ratio(nir - swir2, nir + swir2))).alias("nbr"),
            F.median(ratio(nir - red, nir + red)).alias("ndvi"),
        )
        .where(F.col("clear") >= MIN_CLEAR)
    )


# The real readings contain no zero divisor, so test that rule on made-up numbers.
# The expected answers are what DuckDB 2.0.0 returned for the same divisions.
inf, nan = float("inf"), float("nan")
made_up = spark.createDataFrame(
    [(1.0, 0.0, inf), (-1.0, 0.0, -inf), (0.0, 0.0, nan), (1.0, 4.0, 0.25)],
    "top double, bottom double, duckdb double",
)
wrong = made_up.where(~ratio(F.col("top"), F.col("bottom")).eqNullSafe(F.col("duckdb"))).count()
check("division by zero gives DuckDB's answers", wrong == 0, f"{wrong} of 4 made-up divisions differ")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Save as Delta
# MAGIC One write per fire. `replaceWhere` swaps that fire's rows in a single step, so running a fire
# MAGIC again never duplicates it, and fires already saved stay saved if the quota runs out.

# COMMAND ----------

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.index_medians (
        event_id STRING, point_id STRING, summer BIGINT, satellite STRING, clear BIGINT,
        red DOUBLE, nir DOUBLE, swir2 DOUBLE, nbr DOUBLE, ndvi DOUBLE
    ) USING DELTA
""")
for name in ["stg_points", "stg_fires"]:
    spark.read.parquet(f"{VOLUME}/{name}.parquet").write.mode("overwrite").saveAsTable(f"{SCHEMA}.{name}")

for fire in FIRES:
    started = time.time()
    (
        index_medians(spark.read.parquet(f"{VOLUME}/scenes_{fire}.parquet"))
        .write.mode("overwrite")
        .option("replaceWhere", f"event_id = '{fire}'")
        .saveAsTable(f"{SCHEMA}.index_medians")
    )
    print(f"{fire}: saved in {time.time() - started:.1f} s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Summary by fire and burn severity
# MAGIC Descriptive only: every sampled point, no weights, no screening, and no correction between
# MAGIC satellites, so satellites are kept apart. These are not the project's published results.
# MAGIC Unburned control points have no severity class and get their own group.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT f.fire_name,
# MAGIC        coalesce(p.severity_label, 'unburned control') AS severity,
# MAGIC        m.satellite,
# MAGIC        count(DISTINCT m.point_id) AS points,
# MAGIC        count(*) AS point_summers,
# MAGIC        round(avg(m.clear), 2) AS mean_clear,
# MAGIC        round(avg(m.nbr), 4) AS mean_nbr,
# MAGIC        round(avg(m.ndvi), 4) AS mean_ndvi
# MAGIC FROM workspace.forest.index_medians AS m
# MAGIC JOIN workspace.forest.stg_points AS p ON p.point_id = m.point_id
# MAGIC JOIN workspace.forest.stg_fires AS f ON f.event_id = p.event_id
# MAGIC GROUP BY f.event_id, f.fire_name, p.severity_class, p.severity_label, m.satellite
# MAGIC ORDER BY f.fire_name, p.severity_class NULLS LAST, m.satellite

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Checks on the saved table
# MAGIC These read the Delta table back, so they test what was saved. The DuckDB reference is only
# MAGIC compared, never changed, and no value is clipped.

# COMMAND ----------

saved = spark.table(f"{SCHEMA}.index_medians").where(F.col("event_id").isin(FIRES))
points = spark.table(f"{SCHEMA}.stg_points").select("point_id", F.col("event_id").alias("point_event"))
fires = spark.table(f"{SCHEMA}.stg_fires").select(F.col("event_id").alias("fire_event"))

# One row per point, summer and satellite.
rows, distinct_keys = saved.count(), saved.select(*KEYS).distinct().count()
check("one row per point, summer and satellite", rows == distinct_keys and rows > 0,
      f"{rows:,} rows, {distinct_keys:,} distinct keys")

# Every point links to a fire, and to the same fire the readings came from.
unlinked = (
    saved.select("point_id", "event_id").distinct()
    .join(points, "point_id", "left")
    .join(fires, F.col("point_event") == F.col("fire_event"), "left")
    .where(F.col("fire_event").isNull() | (F.col("fire_event") != F.col("event_id")))
    .count()
)
check("every point links to a fire", unlinked == 0, f"{unlinked} points without a matching fire")

# Full outer join to DuckDB: a row missing on either side stays, with nulls on that side.
reference = spark.read.parquet(*[f"{VOLUME}/reference_{fire}.parquet" for fire in FIRES])
reference = reference.select(*KEYS, *[F.col(c).alias(f"{c}_duckdb") for c in ["clear"] + VALUES])
both = saved.join(reference, KEYS, "full")

no_spark, no_duckdb = F.col("clear").isNull(), F.col("clear_duckdb").isNull()
matched = ~no_spark & ~no_duckdb


def out_of_range(suffix):
    """True when NBR or NDVI is outside -1 to 1, or is null or NaN."""
    inside = F.col(f"nbr{suffix}").between(-1, 1) & F.col(f"ndvi{suffix}").between(-1, 1)
    return ~F.coalesce(inside, F.lit(False))


def difference(column):
    """Absolute difference; infinity when only one side is null, so it can't slip through."""
    a, b = F.col(column), F.col(f"{column}_duckdb")
    return F.when(a.eqNullSafe(b), 0.0).otherwise(F.coalesce(F.abs(a - b), F.lit(float("inf"))))


result = both.agg(
    F.count(F.when(matched, 1)).alias("matched"),
    F.count(F.when(no_spark, 1)).alias("missing_in_spark"),
    F.count(F.when(no_duckdb, 1)).alias("missing_in_duckdb"),
    F.count(F.when(matched & (F.col("clear") != F.col("clear_duckdb")), 1)).alias("clear_mismatches"),
    F.count(F.when(~no_spark & out_of_range(""), 1)).alias("out_spark"),
    F.count(F.when(~no_duckdb & out_of_range("_duckdb"), 1)).alias("out_duckdb"),
    F.count(F.when(matched & (out_of_range("") != out_of_range("_duckdb")), 1)).alias("out_differs"),
    *[F.max(F.when(matched, difference(v))).alias(f"max_{v}") for v in VALUES],
).first()

check("no missing rows on either side",
      result["matched"] > 0 and result["missing_in_spark"] == 0 and result["missing_in_duckdb"] == 0,
      f"{result['matched']:,} matched, {result['missing_in_spark']} missing in Spark, "
      f"{result['missing_in_duckdb']} missing in DuckDB")
check("clear counts agree", result["clear_mismatches"] == 0, f"{result['clear_mismatches']} mismatches")
for v in VALUES:
    largest = result[f"max_{v}"]
    check(f"{v} agrees", largest is not None and largest < TOLERANCE, f"largest difference {largest}")
check("NBR and NDVI out of range only where DuckDB is too",
      result["out_differs"] == 0 and result["out_spark"] == result["out_duckdb"],
      f"{result['out_spark']} rows in Spark, {result['out_duckdb']} in DuckDB, "
      f"{result['out_differs']} not shared")

print("\nRows outside -1 to 1 (left as they are):")
(
    both.where(matched & (out_of_range("") | out_of_range("_duckdb")))
    .select(*KEYS, "clear", "red", "nir", "nbr", "ndvi", "ndvi_duckdb")
    .orderBy("ndvi")
    .show(50, truncate=False)
)

# COMMAND ----------

# Last cell: paste this output back.
failed = [name for name, passed, _ in checks if not passed]
print(f"Spark {spark.version} | fires: {len(FIRES)} | {len(checks) - len(failed)} of {len(checks)} checks passed")
for name, passed, measured in checks:
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {measured}")
if failed:
    raise AssertionError(f"failed checks: {failed}")

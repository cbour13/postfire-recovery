# Databricks notebook source
# MAGIC %md
# MAGIC # Summer medians per point, rebuilt in PySpark
# MAGIC
# MAGIC The local pipeline turns raw satellite readings into one summer median per point, summer and
# MAGIC satellite with a DuckDB query, `index_medians_sql()` in `extract/band_calibration.py`.
# MAGIC This notebook does the same calculation with the PySpark DataFrame API, saves it as a Delta
# MAGIC table, and compares every value with the DuckDB result.
# MAGIC
# MAGIC It works through the fires in batches. A fire is **finished** once its rows are saved and all
# MAGIC its checks have passed. Finished fires are skipped, so after a stop, run the notebook again
# MAGIC and it carries on.
# MAGIC
# MAGIC Before running: upload the files that `databricks_port/prepare_fires.py` writes to the volume below.
# MAGIC If your catalog is not called `workspace`, change it in the next cell and in the SQL cell.

# COMMAND ----------

import time
from functools import reduce

from pyspark.sql import functions as F

SCHEMA = "workspace.forest"
VOLUME = "/Volumes/workspace/forest/raw"

BATCH_SIZE = 6         # fires computed, saved and checked together
BATCHES_PER_RUN = 1    # batches one "Run all" does; 6 is enough for all 36 fires
REDO = []              # event ids to run again although they are finished

SATELLITES = ["L5", "L7", "L8", "L9"]
FIRST_SUMMER, LAST_SUMMER = 1995, 2026
MIN_CLEAR = 3          # clear readings a group needs, as in band_calibration.py
TOLERANCE = 1e-9       # largest difference from DuckDB that still passes

KEYS = ["point_id", "summer", "satellite"]
VALUES = ["red", "nir", "swir2", "nbr", "ndvi"]


def require(name, passed, measured):
    """Print one check that is not about a single fire, and stop if it fails."""
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {measured}")
    if not passed:
        raise AssertionError(f"{name}: {measured}")


print("Spark", spark.version, "| ANSI mode", spark.conf.get("spark.sql.ansi.enabled"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. The calculation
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
require("division by zero gives DuckDB's answers", wrong == 0, f"{wrong} of 4 made-up divisions differ")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Tables, and which fires are left
# MAGIC * `index_medians` holds the medians. `fire_results` holds one row per checked fire, with what
# MAGIC   the checks measured.
# MAGIC * Fires run smallest first, so the first batch is the cheapest.

# COMMAND ----------

RESULT_COLUMNS = """
    event_id STRING, fire_name STRING, passed BOOLEAN, failed_checks STRING,
    input_rows BIGINT, output_rows BIGINT, out_of_range_rows BIGINT,
    max_red DOUBLE, max_nir DOUBLE, max_swir2 DOUBLE, max_nbr DOUBLE, max_ndvi DOUBLE,
    batch_started STRING, save_seconds DOUBLE, check_seconds DOUBLE, spark_version STRING
"""
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.index_medians (
        event_id STRING, point_id STRING, summer BIGINT, satellite STRING, clear BIGINT,
        red DOUBLE, nir DOUBLE, swir2 DOUBLE, nbr DOUBLE, ndvi DOUBLE
    ) USING DELTA
""")
spark.sql(f"CREATE TABLE IF NOT EXISTS {SCHEMA}.fire_results ({RESULT_COLUMNS}) USING DELTA")

# Row counts of the local files, by file name.
expected = {
    row["file"]: int(row["rows"])
    for row in spark.read.option("header", True).csv(f"{VOLUME}/expected_rows.csv").collect()
}
for name in ["stg_points", "stg_fires"]:
    (spark.read.parquet(f"{VOLUME}/{name}.parquet")
     .write.format("delta").mode("overwrite").saveAsTable(f"{SCHEMA}.{name}"))
    rows = spark.table(f"{SCHEMA}.{name}").count()
    require(f"input rows, {name}", rows == expected[name], f"{rows:,} here, {expected[name]:,} locally")

fire_names = {row["event_id"]: row["fire_name"] for row in spark.table(f"{SCHEMA}.stg_fires").collect()}
all_fires = [name.removeprefix("scenes_") for name in expected if name.startswith("scenes_")]
all_fires.sort(key=lambda fire: expected[f"scenes_{fire}"])


def finished_fires():
    return {row["event_id"] for row in spark.table(f"{SCHEMA}.fire_results").where("passed").collect()}


finished = finished_fires()
todo = [fire for fire in all_fires if fire not in finished or fire in REDO]
batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)][:BATCHES_PER_RUN]
print(f"{len(finished)} of {len(all_fires)} fires finished, {len(todo)} to do, "
      f"{sum(len(batch) for batch in batches)} in this run")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. The checks for each fire
# MAGIC They read the saved Delta table back, so they test what was saved. The DuckDB reference is only
# MAGIC compared, never changed, and no value is clipped. A whole batch is checked in one pass, but
# MAGIC every number is counted per fire.

# COMMAND ----------


def out_of_range(suffix=""):
    """True when NBR or NDVI is outside -1 to 1, or is null or NaN."""
    inside = F.col(f"nbr{suffix}").between(-1, 1) & F.col(f"ndvi{suffix}").between(-1, 1)
    return ~F.coalesce(inside, F.lit(False))


def difference(column):
    """Absolute difference; infinity when only one side is null, so it can't slip through."""
    a, b = F.col(column), F.col(f"{column}_duckdb")
    return F.when(a.eqNullSafe(b), 0.0).otherwise(F.coalesce(F.abs(a - b), F.lit(float("inf"))))


def per_fire(grouped):
    """Collect a one-row-per-fire result into {event_id: row as a dict}."""
    return {row["event_id"]: row.asDict() for row in grouped.collect()}


def read_scenes(batch):
    return spark.read.parquet(*[f"{VOLUME}/scenes_{fire}.parquet" for fire in batch])


def read_reference(batch):
    """The DuckDB medians of the batch. The files have no event_id, so add it from the file's name."""
    parts = [spark.read.parquet(f"{VOLUME}/reference_{fire}.parquet").withColumn("event_id", F.lit(fire))
             for fire in batch]
    return reduce(lambda a, b: a.unionByName(b), parts)


def check_batch(batch):
    """Run every check for each fire of the batch: {event_id: (measured numbers, failed check names)}."""
    saved = spark.table(f"{SCHEMA}.index_medians").where(F.col("event_id").isin(batch))
    points = spark.table(f"{SCHEMA}.stg_points").select("point_id", F.col("event_id").alias("point_event"))
    fires = spark.table(f"{SCHEMA}.stg_fires").select(F.col("event_id").alias("fire_event"))

    inputs = per_fire(read_scenes(batch).groupBy("event_id").agg(F.count("*").alias("input_rows")))
    keys = per_fire(saved.groupBy("event_id").agg(F.count("*").alias("output_rows"),
                                                  F.count_distinct(*KEYS).alias("distinct_keys")))
    # A point must link to a fire, and to the same fire its readings came from.
    links = per_fire(
        saved.select("point_id", "event_id").distinct()
        .join(points, "point_id", "left")
        .join(fires, F.col("point_event") == F.col("fire_event"), "left")
        .groupBy("event_id")
        .agg(F.count(F.when(F.col("fire_event").eqNullSafe(F.col("event_id")), None).otherwise(1))
             .alias("unlinked_points"))
    )

    # Full outer join to DuckDB: a row missing on either side stays, with nulls on that side.
    reference = read_reference(batch).select(
        "event_id", *KEYS, *[F.col(c).alias(f"{c}_duckdb") for c in ["clear"] + VALUES])
    both = saved.join(reference, ["event_id"] + KEYS, "full")
    no_spark, no_duckdb = F.col("clear").isNull(), F.col("clear_duckdb").isNull()
    matched = ~no_spark & ~no_duckdb
    compared = per_fire(both.groupBy("event_id").agg(
        F.count(F.when(matched, 1)).alias("matched"),
        F.count(F.when(no_spark, 1)).alias("missing_in_spark"),
        F.count(F.when(no_duckdb, 1)).alias("missing_in_duckdb"),
        F.count(F.when(matched & (F.col("clear") != F.col("clear_duckdb")), 1)).alias("clear_mismatches"),
        F.count(F.when(~no_spark & out_of_range(), 1)).alias("out_of_range_rows"),
        F.count(F.when(~no_duckdb & out_of_range("_duckdb"), 1)).alias("out_of_range_duckdb"),
        F.count(F.when(matched & (out_of_range() != out_of_range("_duckdb")), 1)).alias("out_of_range_differs"),
        *[F.max(F.when(matched, difference(v))).alias(f"max_{v}") for v in VALUES],
    ))

    results = {}
    for fire in batch:
        # A fire absent from one of the results stays at the failing defaults.
        m = {"input_rows": 0, "output_rows": 0, "distinct_keys": 0, "unlinked_points": None, "matched": 0,
             "missing_in_spark": None, "missing_in_duckdb": None, "clear_mismatches": None,
             "out_of_range_rows": None, "out_of_range_duckdb": None, "out_of_range_differs": None,
             **{f"max_{v}": None for v in VALUES}}
        for part in (inputs, keys, links, compared):
            m.update(part.get(fire, {}))
        tests = {
            "input rows match the local file": m["input_rows"] == expected[f"scenes_{fire}"],
            "one row per point, summer and satellite": m["output_rows"] == m["distinct_keys"] > 0,
            "every point links to its fire": m["unlinked_points"] == 0,
            "no missing rows on either side":
                m["matched"] > 0 and m["missing_in_spark"] == 0 and m["missing_in_duckdb"] == 0,
            "clear counts agree": m["clear_mismatches"] == 0,
            **{f"{v} agrees": m[f"max_{v}"] is not None and m[f"max_{v}"] < TOLERANCE for v in VALUES},
            "out of range only where DuckDB is too":
                m["out_of_range_differs"] == 0 and m["out_of_range_rows"] == m["out_of_range_duckdb"],
        }
        results[fire] = (m, [name for name, passed in tests.items() if not passed])
    return results

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Run the batches
# MAGIC For each batch: forget its old results, save its medians, check them, record the results.
# MAGIC * `replaceWhere` swaps the batch's rows in a single step, so running a fire again never
# MAGIC   duplicates it.
# MAGIC * If the run stops between saving and recording, those fires are not marked finished and are
# MAGIC   simply done again.
# MAGIC * If a check fails, the fires that passed are kept and the run stops there.

# COMMAND ----------

for number, batch in enumerate(batches, 1):
    batch_started, clock = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), time.time()
    in_batch = "event_id IN (" + ", ".join(f"'{fire}'" for fire in batch) + ")"

    spark.sql(f"DELETE FROM {SCHEMA}.fire_results WHERE {in_batch}")
    (
        index_medians(read_scenes(batch))
        .write.format("delta").mode("overwrite")
        .option("replaceWhere", in_batch)
        .saveAsTable(f"{SCHEMA}.index_medians")
    )
    save_seconds, clock = time.time() - clock, time.time()
    results = check_batch(batch)
    check_seconds = time.time() - clock

    spark.createDataFrame(
        [(fire, fire_names.get(fire), not failed, "; ".join(failed),
          m["input_rows"], m["output_rows"], m["out_of_range_rows"], *[m[f"max_{v}"] for v in VALUES],
          batch_started, save_seconds, check_seconds, spark.version)
         for fire, (m, failed) in results.items()],
        RESULT_COLUMNS,
    ).write.format("delta").mode("append").saveAsTable(f"{SCHEMA}.fire_results")

    print(f"\nBatch {number} of {len(batches)}: saved in {save_seconds:.1f} s, checked in {check_seconds:.1f} s")
    for fire, (m, failed) in results.items():
        print(f"{'FAIL' if failed else 'PASS'}  {fire} {fire_names.get(fire)}: {m['input_rows']:,} rows in, "
              f"{m['output_rows']:,} out, largest difference {max((m[f'max_{v}'] or 0.0) for v in VALUES)}, "
              f"{m['out_of_range_rows']} out of range")
        if failed:
            print(f"      failed: {failed}\n      measured: {m}")
    if any(failed for _, failed in results.values()):
        raise AssertionError("a check failed, see the FAIL lines above")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Summary by fire and burn severity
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
# MAGIC ORDER BY f.fire_name, f.event_id, p.severity_class NULLS LAST, m.satellite

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. All finished fires together
# MAGIC Paste the output of this cell and of the batch cell back.

# COMMAND ----------

finished = sorted(finished_fires())
saved = spark.table(f"{SCHEMA}.index_medians").where(F.col("event_id").isin(finished))
passed = spark.table(f"{SCHEMA}.fire_results").where("passed")

print("Rows outside -1 to 1 (left as they are, and the same in DuckDB):")
saved.where(out_of_range()).select("event_id", *KEYS, "clear", "nbr", "ndvi").orderBy("ndvi").show(50, truncate=False)

totals = passed.agg(
    F.count("*").alias("fires"), F.sum("input_rows").alias("input_rows"),
    F.sum("output_rows").alias("output_rows"), F.sum("out_of_range_rows").alias("out_of_range_rows"),
    *[F.max(f"max_{v}").alias(f"max_{v}") for v in VALUES],
).first()
timing = passed.select("batch_started", "save_seconds", "check_seconds").distinct().agg(
    F.count("*").alias("batches"), F.sum("save_seconds").alias("save"), F.sum("check_seconds").alias("check")).first()
rows, distinct_keys = saved.count(), saved.select(*KEYS).distinct().count()
expected_input = sum(expected[f"scenes_{fire}"] for fire in finished)

require("one result per finished fire", totals["fires"] == len(finished) > 0,
        f"{totals['fires']} results, {len(finished)} fires")
require("input rows, all finished fires", totals["input_rows"] == expected_input,
        f"{totals['input_rows']:,} here, {expected_input:,} locally")
require("one row per point, summer and satellite, all finished fires",
        rows == distinct_keys == totals["output_rows"],
        f"{rows:,} rows, {distinct_keys:,} distinct keys, {totals['output_rows']:,} when checked")
print("largest difference from DuckDB:", ", ".join(f"{v} {totals[f'max_{v}']}" for v in VALUES))
print("rows out of range:", totals["out_of_range_rows"])
print(f"time in {timing['batches']} batches: {timing['save']:.1f} s saving, {timing['check']:.1f} s checking")
print(f"\nSpark {spark.version} | {len(finished)} of {len(all_fires)} fires finished"
      + ("" if len(finished) == len(all_fires) else " | run the notebook again for the next batch"))

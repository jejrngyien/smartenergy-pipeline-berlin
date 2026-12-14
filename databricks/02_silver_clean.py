# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Silver: bereinigen und prüfen
# MAGIC 1. **Deduplizieren:** pro Stunde bleibt der zuletzt geladene Wert.
# MAGIC 2. **Qualitätsregeln** (`lakehouse.QUALITY_RULES`): Verstöße gehen mit Regelname in
# MAGIC    `silver_quarantine`, gültige Zeilen per `MERGE` in `silver_measurements`.
# MAGIC 3. **Lücken** im Stundenraster zählen.
# MAGIC 4. Ergebnis als Zeile in `dq_runs`. Liegt der Anteil gültiger Zeilen unter
# MAGIC    `min_valid_ratio`, bricht der Job ab, bevor Gold mit schlechten Daten rechnet.

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

from pyspark.sql import functions as F

dbutils.widgets.text("min_valid_ratio", "0.95")
min_valid_ratio = float(dbutils.widgets.get("min_valid_ratio"))

bronze = spark.table(T.bronze)
deduped = lh.deduplicate(bronze)
valid, rejected = lh.split_quality(deduped)

n_bronze = bronze.count()
n_deduped = deduped.count()
n_valid = valid.count()
n_rejected = rejected.count()

# COMMAND ----------

lh.merge_into(spark, lh.silver_columns(valid), T.silver, keys=["ts"])

if n_rejected:
    # Schlüssel (ts, _batch_id): ein erneuter Lauf legt dieselbe fehlerhafte Zeile nicht doppelt ab.
    lh.merge_into(
        spark, rejected.withColumn("_checked_at", F.current_timestamp()), T.quarantine,
        keys=["ts", "_batch_id"],
    )

gaps = lh.find_gaps(spark, spark.table(T.silver))
n_gaps = gaps.count()
display(gaps.limit(20))

# COMMAND ----------

ratio = n_valid / n_deduped if n_deduped else 1.0
report = spark.createDataFrame(
    [(n_bronze, n_bronze - n_deduped, n_valid, n_rejected, n_gaps, float(ratio))],
    "bronze_rows long, duplicates long, valid_rows long, rejected_rows long, "
    "missing_hours long, valid_ratio double",
).withColumn("run_at", F.current_timestamp())
report.write.format("delta").mode("append").saveAsTable(T.dq_runs)
display(report)

if ratio < min_valid_ratio:
    raise ValueError(
        f"Datenqualität zu schlecht: {ratio:.1%} gültig (Minimum {min_valid_ratio:.0%}). "
        f"Details in {T.quarantine}."
    )

# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Bronze: Rohdaten laden
# MAGIC Lädt stündliche Last- und Temperaturwerte **unverändert** in `bronze_measurements`
# MAGIC (nur anhängen, nie überschreiben). Jeder Lauf bekommt eine `_batch_id`.
# MAGIC
# MAGIC - Erster Lauf: Historie von `bootstrap_days` Tagen.
# MAGIC - Danach: alles ab dem letzten geladenen Zeitstempel bis zur aktuellen Stunde.
# MAGIC - `inject_issues = true` baut doppelte Zeitstempel, negative Werte und eine Lücke ein,
# MAGIC   damit man in Silver sieht, wie die Qualitätsprüfung greift.

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

import uuid

import pandas as pd

from smartenergy.data_source import generate_synthetic, load_csv, to_naive_utc

dbutils.widgets.dropdown("source", "synthetic", ["synthetic", "csv"])
dbutils.widgets.text("csv_path", "")  # z. B. /Volumes/workspace/smartenergy/raw/smard.csv
dbutils.widgets.text("bootstrap_days", str(config.BOOTSTRAP_DAYS))
dbutils.widgets.dropdown("inject_issues", "false", ["false", "true"])

source = dbutils.widgets.get("source")
now = to_naive_utc(pd.Timestamp.now(tz="UTC")).floor("h")

if spark.catalog.tableExists(T.bronze):
    # Als Text holen: so verschiebt die Zeitzone des Treibers den Wert nicht.
    last = spark.sql(f"SELECT date_format(max(ts), 'yyyy-MM-dd HH:mm:ss') FROM {T.bronze}").first()[0]
    start = pd.Timestamp(last) + pd.Timedelta(hours=1)
else:
    start = now - pd.Timedelta(days=int(dbutils.widgets.get("bootstrap_days")))
end = now
print(f"Lade [{start}, {end})")

# COMMAND ----------

if source == "synthetic":
    pdf = generate_synthetic(start, end, seed=config.SYNTHETIC_SEED)
else:
    pdf = load_csv(dbutils.widgets.get("csv_path"))
    pdf = pdf[(pdf["ts"] >= start) & (pdf["ts"] < end)]

if dbutils.widgets.get("inject_issues") == "true":
    pdf = lh.inject_issues(pdf)

batch_id = str(uuid.uuid4())
if pdf.empty:
    print("Keine neuen Daten.")
else:
    lh.to_bronze(spark, pdf, source, batch_id).write.format("delta").mode("append").saveAsTable(
        T.bronze
    )
    print(f"{len(pdf)} Zeilen in {T.bronze} (Batch {batch_id})")

dbutils.jobs.taskValues.set("rows_loaded", int(len(pdf)))

# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Gold: Prognose, Modellgüte, Tageswerte
# MAGIC Nutzt **denselben Modellcode** wie die Airflow-Variante (`smartenergy.model`):
# MAGIC Gradient Boosting gegen die saisonale Naive-Baseline, 14 Tage Testzeitraum,
# MAGIC danach 24-h-Prognose. Die Daten (zwei Jahre stündlich, ca. 17.500 Zeilen) passen
# MAGIC bequem in pandas; Spark übernimmt Laden, Aggregation und das Schreiben.

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

import pandas as pd
from pyspark.sql import functions as F

from smartenergy.data_source import generate_synthetic
from smartenergy.model import forecast_next_24h, train_and_evaluate

history = spark.table(T.silver).select("ts", "load_mw", "temperature_c").toPandas()
model, metrics = train_and_evaluate(history, test_days=14, seed=0)

last = history["ts"].max()
# Platzhalter für eine Wettervorhersage, wie in pipeline.train_and_forecast.
future_temp = generate_synthetic(
    last + pd.Timedelta(hours=1), last + pd.Timedelta(hours=25), seed=config.SYNTHETIC_SEED
)
forecast = forecast_next_24h(model, history, future_temp)

# COMMAND ----------

fc = pd.concat(
    [
        forecast[["ts", "predicted_mw"]].assign(model=config.MODEL_ML),
        forecast[["ts", "naive_mw"]]
        .rename(columns={"naive_mw": "predicted_mw"})
        .dropna()
        .assign(model=config.MODEL_NAIVE),
    ],
    ignore_index=True,
)
fc_df = spark.createDataFrame(fc, "ts timestamp, predicted_mw double, model string").withColumn(
    "created_at", F.current_timestamp()
)
lh.merge_into(spark, fc_df, T.gold_forecasts, keys=["ts", "model"])

metrics_df = spark.createDataFrame(
    pd.DataFrame([m.as_dict() for m in metrics]),
    "model string, mae double, rmse double, mape double, n_test long",
).withColumn("run_at", F.current_timestamp())
metrics_df.write.format("delta").mode("append").saveAsTable(T.gold_metrics)

lh.daily_load(spark.table(T.silver)).write.format("delta").mode("overwrite").saveAsTable(
    T.gold_daily
)

display(metrics_df)

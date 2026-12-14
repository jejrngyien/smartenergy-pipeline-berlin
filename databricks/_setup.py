# Databricks notebook source
# MAGIC %md
# MAGIC ### Gemeinsames Setup
# MAGIC Wird von den anderen Notebooks per `%run ./_setup` eingebunden: Paketpfad, Zeitzone,
# MAGIC Parameter und Schema im Unity Catalog.

# COMMAND ----------

import os
import sys

# Das Repo liegt als Git-Folder im Workspace; der Code unter src/ wird direkt importiert.
SRC = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Alle Zeitstempel sind UTC, wie in der TimescaleDB-Variante.
spark.conf.set("spark.sql.session.timeZone", "UTC")

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "smartenergy")

from smartenergy import config, lakehouse as lh  # noqa: E402

T = lh.Tables(dbutils.widgets.get("catalog"), dbutils.widgets.get("schema"))
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {T.catalog}.{T.schema}")
print(f"Schema: {T.catalog}.{T.schema}")

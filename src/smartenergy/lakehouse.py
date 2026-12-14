"""Lakehouse-Schicht für Databricks: Bronze, Silver und Gold als Delta-Tabellen.

Die Funktionen hier enthalten die Fachlogik der Medallion-Architektur. Die Notebooks unter
`databricks/` rufen sie nur auf, genau wie der Airflow-DAG die Funktionen aus `pipeline` nutzt.
So lassen sich Deduplizierung, Qualitätsregeln und Lückenprüfung lokal mit PySpark testen.

- Bronze: Rohdaten unverändert plus Lademetadaten (`_source`, `_batch_id`, `_ingested_at`).
- Silver: pro Stunde genau ein Wert, Qualitätsregeln geprüft, fehlerhafte Zeilen in Quarantäne.
- Gold: Prognosen, Modellgüte und Tageswerte für Dashboards.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

# Qualitätsregeln als SQL-Ausdrücke: Name -> Bedingung, die eine gültige Zeile erfüllt.
# Ergibt eine Regel NULL (z. B. `load_mw > 0` bei fehlender Last), zählt sie als erfüllt;
# fehlende Werte meldet allein die passende `*_not_null`-Regel.
QUALITY_RULES: dict[str, str] = {
    "ts_not_null": "ts IS NOT NULL",
    "load_not_null": "load_mw IS NOT NULL",
    "load_positive": "load_mw > 0",
    "load_plausible": "load_mw < 5000",
    "temperature_plausible": "temperature_c BETWEEN -35 AND 45",
}


@dataclass(frozen=True)
class Tables:
    """Vollständige Tabellennamen im Unity Catalog (`katalog.schema.tabelle`)."""

    catalog: str = "workspace"
    schema: str = "smartenergy"

    def _t(self, name: str) -> str:
        return f"{self.catalog}.{self.schema}.{name}"

    @property
    def bronze(self) -> str:
        return self._t("bronze_measurements")

    @property
    def silver(self) -> str:
        return self._t("silver_measurements")

    @property
    def quarantine(self) -> str:
        return self._t("silver_quarantine")

    @property
    def dq_runs(self) -> str:
        return self._t("dq_runs")

    @property
    def gold_forecasts(self) -> str:
        return self._t("gold_forecasts")

    @property
    def gold_metrics(self) -> str:
        return self._t("gold_model_metrics")

    @property
    def gold_daily(self) -> str:
        return self._t("gold_daily_load")


# ---------------------------------------------------------------- Bronze


def to_bronze(
    spark: SparkSession, pdf: pd.DataFrame, source: str, batch_id: str
) -> DataFrame:
    """Macht aus einem pandas-Frame (`ts`, `load_mw`, `temperature_c`) einen Bronze-Batch."""
    df = spark.createDataFrame(
        pdf[["ts", "load_mw", "temperature_c"]].astype(
            {"load_mw": "float64", "temperature_c": "float64"}
        ),
        schema="ts timestamp, load_mw double, temperature_c double",
    )
    # pandas kennt nur NaN, Spark unterscheidet NaN und NULL. Fehlende Werte werden NULL,
    # damit die Regel `load_not_null` greift.
    for c in ("load_mw", "temperature_c"):
        df = df.withColumn(c, F.when(F.isnan(c), None).otherwise(F.col(c)))
    return (
        df.withColumn("_source", F.lit(source))
        .withColumn("_batch_id", F.lit(batch_id))
        .withColumn("_ingested_at", F.current_timestamp())
    )


def inject_issues(pdf: pd.DataFrame, every: int = 500) -> pd.DataFrame:
    """Baut für Demos typische Fehler aus echten Messreihen ein.

    Jede `every`-te Stunde kommt doppelt mit leicht anderem Wert (doppelter Zeitstempel),
    jede `every`-te Stunde (versetzt) bekommt einen negativen Lastwert, und eine Stunde fehlt.
    """
    if pdf.empty:
        return pdf
    dup = pdf.iloc[::every].copy()
    dup["load_mw"] = dup["load_mw"] * 1.02
    bad = pdf.iloc[every // 2 :: every].copy()
    bad["load_mw"] = -bad["load_mw"]
    keep = pdf.drop(index=pdf.index[len(pdf) // 2])  # eine Lücke
    keep = keep.drop(index=bad.index, errors="ignore")
    return pd.concat([keep, dup, bad], ignore_index=True)


# ---------------------------------------------------------------- Silver


def deduplicate(df: DataFrame) -> DataFrame:
    """Pro Zeitstempel bleibt die zuletzt geladene Zeile (größtes `_ingested_at`, dann `_batch_id`)."""
    w = Window.partitionBy("ts").orderBy(F.col("_ingested_at").desc(), F.col("_batch_id").desc())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")


def split_quality(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Teilt in gültige Zeilen und Quarantäne. Die Quarantäne nennt die verletzten Regeln."""
    failed = [
        F.when(~F.coalesce(F.expr(cond), F.lit(True)), F.lit(name))
        for name, cond in QUALITY_RULES.items()
    ]
    tagged = df.withColumn("_failed_rules", F.array_compact(F.array(*failed)))
    valid = tagged.filter(F.size("_failed_rules") == 0).drop("_failed_rules")
    rejected = tagged.filter(F.size("_failed_rules") > 0)
    return valid, rejected


def find_gaps(spark: SparkSession, df: DataFrame) -> DataFrame:
    """Liefert alle fehlenden Stunden zwischen erstem und letztem Zeitstempel (Spalte `ts`)."""
    # Alles in Spark rechnen: kein collect(), also keine Zeitzonenverschiebung im Treiber.
    grid = df.agg(F.min("ts").alias("lo"), F.max("ts").alias("hi")).select(
        F.explode(F.sequence("lo", "hi", F.expr("interval 1 hour"))).alias("ts")
    )
    return grid.join(df.select("ts").distinct(), "ts", "left_anti").orderBy("ts")


def silver_columns(df: DataFrame) -> DataFrame:
    """Spalten der Silver-Tabelle: Messwerte plus Herkunft und Ladezeit."""
    return df.select(
        "ts", "load_mw", "temperature_c", F.col("_source").alias("source"),
        F.col("_ingested_at").alias("ingested_at"),
    )


# ---------------------------------------------------------------- Gold


def daily_load(silver: DataFrame) -> DataFrame:
    """Tageswerte für Dashboards: Mittel, Minimum, Spitze, Energie und Abdeckung."""
    return (
        silver.groupBy(F.to_date("ts").alias("day"))
        .agg(
            F.round(F.avg("load_mw"), 2).alias("avg_load_mw"),
            F.round(F.min("load_mw"), 2).alias("min_load_mw"),
            F.round(F.max("load_mw"), 2).alias("peak_load_mw"),
            F.round(F.sum("load_mw"), 1).alias("energy_mwh"),
            F.round(F.avg("temperature_c"), 2).alias("avg_temperature_c"),
            F.count("*").alias("hours_covered"),
        )
        .orderBy("day")
    )


# ---------------------------------------------------------------- Schreiben


def merge_into(spark: SparkSession, df: DataFrame, table: str, keys: list[str]) -> None:
    """Idempotenter Upsert in eine Delta-Tabelle (legt sie beim ersten Lauf an).

    Gegenstück zu `INSERT ... ON CONFLICT DO UPDATE` in `db.py`.
    """
    if not spark.catalog.tableExists(table):
        df.write.format("delta").saveAsTable(table)
        return
    view = "_merge_src_" + table.replace(".", "_")
    df.createOrReplaceTempView(view)
    on = " AND ".join(f"t.{k} = s.{k}" for k in keys)
    spark.sql(
        f"MERGE INTO {table} t USING {view} s ON {on} "
        "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    )


def union_all(frames: list[DataFrame]) -> DataFrame:
    return reduce(lambda a, b: a.unionByName(b), frames)

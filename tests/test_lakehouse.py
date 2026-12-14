"""Tests der Lakehouse-Logik mit lokalem PySpark (ohne Delta).

Wird übersprungen, wenn PySpark nicht installiert ist: `pip install -e ".[dev,spark]"`.
"""

from datetime import datetime

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from smartenergy import lakehouse as lh  # noqa: E402
from smartenergy.data_source import generate_synthetic  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = (
        SparkSession.builder.master("local[1]")
        .appName("smartenergy-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield s
    s.stop()


def _bronze(spark, pdf, batch):
    return lh.to_bronze(spark, pdf, "synthetic", batch)


def test_to_bronze_adds_metadata(spark):
    pdf = generate_synthetic("2026-01-01", "2026-01-02")
    df = _bronze(spark, pdf, "b1")
    assert df.count() == 24
    assert {"_source", "_batch_id", "_ingested_at"} <= set(df.columns)


def test_deduplicate_keeps_latest_batch(spark):
    pdf = generate_synthetic("2026-01-01", "2026-01-01 03:00")
    first = _bronze(spark, pdf, "b1").withColumn("_ingested_at", F.lit(datetime(2026, 1, 1)))
    newer = pdf.assign(load_mw=pdf["load_mw"] + 1)
    second = _bronze(spark, newer, "b2").withColumn("_ingested_at", F.lit(datetime(2026, 1, 2)))
    out = lh.deduplicate(first.unionByName(second)).orderBy("ts").toPandas()
    assert len(out) == 3
    assert (out["_batch_id"] == "b2").all()
    assert out["load_mw"].tolist() == pytest.approx(newer["load_mw"].tolist())


def test_split_quality_names_failed_rules(spark):
    pdf = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 02:00"]),
            "load_mw": [1000.0, -5.0, None],
            "temperature_c": [3.0, 80.0, 2.0],
        }
    )
    valid, rejected = lh.split_quality(_bronze(spark, pdf, "b1"))
    assert valid.count() == 1
    rej = rejected.toPandas()
    rules = {ts.hour: set(r) for ts, r in zip(rej["ts"], rej["_failed_rules"])}
    assert rules[1] == {"load_positive", "temperature_plausible"}
    assert rules[2] == {"load_not_null"}


def test_find_gaps(spark):
    pdf = generate_synthetic("2026-01-01", "2026-01-02")
    pdf = pdf.drop(index=[5, 6])
    gaps = lh.find_gaps(spark, _bronze(spark, pdf, "b1")).toPandas()
    assert gaps["ts"].dt.hour.tolist() == [5, 6]


def test_inject_issues_is_caught_by_silver_logic(spark):
    pdf = generate_synthetic("2026-01-01", "2026-03-01")
    dirty = lh.inject_issues(pdf, every=500)
    bronze = _bronze(spark, dirty, "b1")
    deduped = lh.deduplicate(bronze)
    assert deduped.count() < bronze.count()
    assert deduped.groupBy("ts").count().filter("count > 1").count() == 0
    valid, rejected = lh.split_quality(deduped)
    assert rejected.count() > 0
    assert valid.filter("load_mw <= 0").count() == 0
    assert lh.find_gaps(spark, valid).count() >= 1


def test_daily_load(spark):
    pdf = generate_synthetic("2026-01-01", "2026-01-03")
    silver = lh.silver_columns(_bronze(spark, pdf, "b1"))
    out = lh.daily_load(silver).toPandas()
    assert len(out) == 2
    assert (out["hours_covered"] == 24).all()
    assert (out["peak_load_mw"] >= out["avg_load_mw"]).all()


def test_table_names():
    t = lh.Tables(catalog="workspace", schema="smartenergy")
    assert t.silver == "workspace.smartenergy.silver_measurements"

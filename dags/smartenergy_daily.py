"""Airflow-DAG: täglich Daten laden, Modell trainieren und Day-Ahead-Prognose schreiben.

Ablauf:  init_db  ->  bootstrap  ->  ingest_interval  ->  train_and_forecast
"""

from __future__ import annotations

import pendulum
from airflow.decorators import dag, task

DEFAULT_ARGS = {"owner": "junior", "retries": 2, "retry_delay": pendulum.duration(minutes=5)}


@dag(
    dag_id="smartenergy_daily",
    description="Ingestion, Training und Day-Ahead-Prognose der Berliner Stromlast",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["energy", "forecasting", "timescaledb"],
)
def smartenergy_daily():
    @task
    def init_db() -> None:
        from smartenergy import db

        db.init_db(db.get_engine())

    @task
    def bootstrap(data_interval_end=None) -> int:
        """Beim ersten Lauf die Historie laden, danach ein No-op."""
        from smartenergy import db, pipeline

        return pipeline.bootstrap_if_empty(db.get_engine(), data_interval_end)

    @task
    def ingest_interval(data_interval_start=None, data_interval_end=None) -> int:
        """Stundenwerte des Datenintervalls laden (idempotenter Upsert)."""
        from smartenergy import db, pipeline

        return pipeline.ingest(db.get_engine(), data_interval_start, data_interval_end)

    @task
    def train_and_forecast() -> dict:
        from smartenergy import db, pipeline

        result = pipeline.train_and_forecast(db.get_engine())
        return {m.model: round(m.mae, 2) for m in result["metrics"]}

    init_db() >> bootstrap() >> ingest_interval() >> train_and_forecast()


smartenergy_daily()

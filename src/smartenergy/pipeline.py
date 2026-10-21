"""Pipeline-Schritte: Ingestion, Bootstrap, Training und Prognose.

Diese Funktionen kennt sowohl der Airflow-DAG als auch die CLI. Alle Schritte sind
idempotent: Ein erneuter Lauf mit denselben Parametern ändert den Datenbestand nicht.
"""

from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy.engine import Engine

from . import config, db
from .data_source import generate_synthetic, load_csv, to_naive_utc
from .model import forecast_next_24h, train_and_evaluate

log = logging.getLogger(__name__)


def ingest(
    engine: Engine,
    start,
    end,
    source: str = "synthetic",
    csv_path: str | None = None,
    seed: int = config.SYNTHETIC_SEED,
) -> int:
    """Lädt Stundenwerte im Intervall [start, end) und schreibt sie per Upsert in die Datenbank."""
    start, end = to_naive_utc(start), to_naive_utc(end)
    if source == "synthetic":
        df = generate_synthetic(start, end, seed=seed)
    elif source == "csv":
        if not csv_path:
            raise ValueError("Für source='csv' wird csv_path benötigt.")
        df = load_csv(csv_path)
        df = df[(df["ts"] >= start) & (df["ts"] < end)]
    else:
        raise ValueError(f"Unbekannte Quelle: {source}")
    n = db.upsert_measurements(engine, df)
    log.info("Ingestion %s bis %s: %d Zeilen", start, end, n)
    return n


def bootstrap_if_empty(engine: Engine, end, days: int = config.BOOTSTRAP_DAYS) -> int:
    """Lädt beim ersten Start `days` Tage Historie bis `end`; sonst passiert nichts."""
    if db.count_measurements(engine) > 0:
        return 0
    end = to_naive_utc(end)
    return ingest(engine, end - pd.Timedelta(days=days), end)


def train_and_forecast(engine: Engine, seed: int = 0, test_days: int = 14) -> dict:
    """Trainiert, bewertet und schreibt die Prognose für die nächsten 24 Stunden in die Datenbank."""
    history = db.read_measurements(engine)
    model, metrics = train_and_evaluate(history, test_days=test_days, seed=seed)

    last = history["ts"].max()
    # Platzhalter für eine Wettervorhersage: synthetische Temperatur der Folgestunden.
    future_temp = generate_synthetic(
        last + pd.Timedelta(hours=1), last + pd.Timedelta(hours=25), seed=config.SYNTHETIC_SEED
    )
    forecast = forecast_next_24h(model, history, future_temp)

    now = db.utc_now()
    db.write_forecasts(engine, forecast[["ts", "predicted_mw"]], config.MODEL_ML, now)
    db.write_forecasts(
        engine,
        forecast[["ts", "naive_mw"]].rename(columns={"naive_mw": "predicted_mw"}).dropna(),
        config.MODEL_NAIVE,
        now,
    )
    db.write_metrics(engine, [m.as_dict() for m in metrics], now)
    return {"metrics": metrics, "forecast": forecast, "run_at": now}

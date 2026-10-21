"""Datenbankschicht: Schema, TimescaleDB-Hypertable, idempotente Upserts und Lesezugriffe.

Auf PostgreSQL/TimescaleDB wird `measurements` zur Hypertable. Auf SQLite (lokale Demo,
Tests) laufen dieselben Tabellen als normale Tabellen.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    select,
    text,
)
from sqlalchemy.engine import Engine

from . import config

metadata = MetaData()

measurements = Table(
    "measurements",
    metadata,
    Column("ts", DateTime, primary_key=True),
    Column("load_mw", Float, nullable=False),
    Column("temperature_c", Float),
)

forecasts = Table(
    "forecasts",
    metadata,
    Column("ts", DateTime, primary_key=True),
    Column("model", String(64), primary_key=True),
    Column("predicted_mw", Float, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

model_metrics = Table(
    "model_metrics",
    metadata,
    Column("run_at", DateTime, primary_key=True),
    Column("model", String(64), primary_key=True),
    Column("mae", Float),
    Column("rmse", Float),
    Column("mape", Float),
    Column("n_test", Integer),
)


def get_engine(url: str | None = None) -> Engine:
    return create_engine(url or config.DATABASE_URL, future=True)


def utc_now() -> datetime:
    """Aktuelle UTC-Zeit ohne Zeitzone (Format der Datenbank)."""
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def init_db(engine: Engine) -> None:
    """Legt Tabellen an; auf PostgreSQL zusätzlich die Hypertable."""
    metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb"))
            conn.execute(
                text(
                    "SELECT create_hypertable('measurements', 'ts', "
                    "if_not_exists => TRUE, migrate_data => TRUE)"
                )
            )


def _insert(engine: Engine, table: Table):
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    return insert(table)


def _frame(conn, stmt, time_col: str) -> pd.DataFrame:
    """Liest ein Statement als DataFrame mit reinen str-Spaltennamen und datetime64-Zeitspalte."""
    # Bewusst ohne pd.read_sql: so läuft derselbe Code mit SQLAlchemy 1.4 (Airflow 2.x) und 2.x.
    result = conn.execute(stmt)
    df = pd.DataFrame(result.fetchall(), columns=[str(k) for k in result.keys()])
    df[time_col] = pd.to_datetime(df[time_col])
    return df


def _clean(value):
    return None if pd.isna(value) else float(value)


def upsert_measurements(engine: Engine, df: pd.DataFrame) -> int:
    """Schreibt Messwerte; vorhandene Zeitstempel werden aktualisiert (idempotent)."""
    if df.empty:
        return 0
    rows = [
        {
            "ts": pd.Timestamp(r.ts).to_pydatetime(),
            "load_mw": float(r.load_mw),
            "temperature_c": _clean(r.temperature_c),
        }
        for r in df.itertuples(index=False)
    ]
    ins = _insert(engine, measurements)
    stmt = ins.on_conflict_do_update(
        index_elements=["ts"],
        set_={"load_mw": ins.excluded.load_mw, "temperature_c": ins.excluded.temperature_c},
    )
    with engine.begin() as conn:
        conn.execute(stmt, rows)
    return len(rows)


def read_measurements(engine: Engine, since=None) -> pd.DataFrame:
    stmt = select(measurements).order_by(measurements.c.ts)
    if since is not None:
        stmt = stmt.where(measurements.c.ts >= pd.Timestamp(since).to_pydatetime())
    with engine.connect() as conn:
        return _frame(conn, stmt, "ts")


def count_measurements(engine: Engine) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text("SELECT COUNT(*) FROM measurements")).scalar_one())


def write_forecasts(engine: Engine, df: pd.DataFrame, model: str, created_at: datetime) -> int:
    """Speichert Prognosen (Spalten `ts`, `predicted_mw`) für ein Modell; überschreibt gleiche Stunden."""
    if df.empty:
        return 0
    rows = [
        {
            "ts": pd.Timestamp(r.ts).to_pydatetime(),
            "model": model,
            "predicted_mw": float(r.predicted_mw),
            "created_at": created_at,
        }
        for r in df.itertuples(index=False)
    ]
    ins = _insert(engine, forecasts)
    stmt = ins.on_conflict_do_update(
        index_elements=["ts", "model"],
        set_={"predicted_mw": ins.excluded.predicted_mw, "created_at": ins.excluded.created_at},
    )
    with engine.begin() as conn:
        conn.execute(stmt, rows)
    return len(rows)


def read_forecasts(engine: Engine, since=None) -> pd.DataFrame:
    stmt = select(forecasts).order_by(forecasts.c.ts, forecasts.c.model)
    if since is not None:
        stmt = stmt.where(forecasts.c.ts >= pd.Timestamp(since).to_pydatetime())
    with engine.connect() as conn:
        return _frame(conn, stmt, "ts")


def write_metrics(engine: Engine, rows: list[dict], run_at: datetime) -> None:
    """Speichert Gütemaße pro Modell; jede Trainingsrunde bleibt als eigene Zeile erhalten."""
    payload = [{**row, "run_at": run_at} for row in rows]
    with engine.begin() as conn:
        conn.execute(model_metrics.insert(), payload)


def read_metrics(engine: Engine) -> pd.DataFrame:
    stmt = select(model_metrics).order_by(model_metrics.c.run_at.desc(), model_metrics.c.model)
    with engine.connect() as conn:
        return _frame(conn, stmt, "run_at")

import pandas as pd

from smartenergy import db
from smartenergy.data_source import generate_synthetic


def test_upsert_is_idempotent(engine):
    df = generate_synthetic("2026-01-01", "2026-01-03")
    db.upsert_measurements(engine, df)
    db.upsert_measurements(engine, df)
    assert db.count_measurements(engine) == len(df)


def test_upsert_updates_existing_values(engine):
    df = generate_synthetic("2026-01-01", "2026-01-02")
    db.upsert_measurements(engine, df)
    changed = df.assign(load_mw=df["load_mw"] + 1.0)
    db.upsert_measurements(engine, changed)
    stored = db.read_measurements(engine)
    assert stored["load_mw"].round(2).tolist() == changed["load_mw"].round(2).tolist()


def test_read_since_filters(engine):
    db.upsert_measurements(engine, generate_synthetic("2026-01-01", "2026-01-05"))
    out = db.read_measurements(engine, since="2026-01-03")
    assert out["ts"].min() == pd.Timestamp("2026-01-03")


def test_missing_temperature_is_stored_as_null(engine):
    df = generate_synthetic("2026-01-01", "2026-01-02").assign(temperature_c=float("nan"))
    db.upsert_measurements(engine, df)
    assert db.read_measurements(engine)["temperature_c"].isna().all()


def test_forecast_roundtrip_and_overwrite(engine):
    fc = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=3, freq="h"),
                       "predicted_mw": [1.0, 2.0, 3.0]})
    now = db.utc_now()
    db.write_forecasts(engine, fc, "m", now)
    db.write_forecasts(engine, fc.assign(predicted_mw=[9.0, 9.0, 9.0]), "m", now)
    out = db.read_forecasts(engine)
    assert len(out) == 3 and out["predicted_mw"].eq(9.0).all()

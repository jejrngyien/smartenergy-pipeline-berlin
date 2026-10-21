import pandas as pd
import pytest

from smartenergy import config, db, pipeline
from smartenergy.data_source import generate_synthetic
from smartenergy.features import FEATURES, make_features
from smartenergy.model import train_and_evaluate


def test_features_no_future_leakage():
    """Lags schauen mindestens 24 Stunden zurück: lag_24 einer Zeile ist der Wert von vor 24 h."""
    df = generate_synthetic("2026-01-01", "2026-01-20")
    feats = make_features(df)
    row = 200
    assert feats.loc[row, "lag_24"] == df.loc[row - 24, "load_mw"]
    assert feats.loc[row, "lag_168"] == df.loc[row - 168, "load_mw"]
    assert set(FEATURES) <= set(feats.columns)


def test_features_respect_gaps():
    df = generate_synthetic("2026-01-01", "2026-01-20").drop(index=range(100, 110))
    feats = make_features(df)
    assert len(feats) == 19 * 24  # Raster wird aufgefüllt
    assert feats["load_mw"].isna().sum() == 10


def test_ml_model_beats_seasonal_naive(filled_engine):
    history = db.read_measurements(filled_engine)
    _, metrics = train_and_evaluate(history, test_days=14)
    by_name = {m.model: m for m in metrics}
    assert by_name[config.MODEL_ML].mae < by_name[config.MODEL_NAIVE].mae
    assert by_name[config.MODEL_ML].mape < 5.0


def test_too_little_data_raises(engine):
    db.upsert_measurements(engine, generate_synthetic("2026-01-01", "2026-01-10"))
    with pytest.raises(ValueError, match="Zu wenig Daten"):
        train_and_evaluate(db.read_measurements(engine))


def test_end_to_end_pipeline(filled_engine):
    result = pipeline.train_and_forecast(filled_engine)
    last = db.read_measurements(filled_engine)["ts"].max()

    fc = db.read_forecasts(filled_engine)
    ml = fc[fc["model"] == config.MODEL_ML]
    assert len(ml) == 24
    assert ml["ts"].min() == last + pd.Timedelta(hours=1)
    assert ml["ts"].max() == last + pd.Timedelta(hours=24)
    assert set(fc["model"]) == {config.MODEL_ML, config.MODEL_NAIVE}

    # Prognose liegt nahe an den (hier bekannten) synthetischen Zukunftswerten.
    truth = generate_synthetic(last + pd.Timedelta(hours=1), last + pd.Timedelta(hours=25))
    mape = (abs(ml["predicted_mw"].to_numpy() - truth["load_mw"].to_numpy())
            / truth["load_mw"].to_numpy()).mean() * 100
    assert mape < 6.0

    stored = db.read_metrics(filled_engine)
    assert len(stored) == 2 and result["run_at"] == stored["run_at"].iloc[0]


def test_pipeline_rerun_is_idempotent(filled_engine):
    before = db.count_measurements(filled_engine)
    pipeline.bootstrap_if_empty(filled_engine, "2026-06-01")  # No-op, DB ist gefüllt
    pipeline.ingest(filled_engine, "2026-05-30", "2026-06-01")  # Upsert, keine Duplikate
    assert db.count_measurements(filled_engine) == before


def test_ingest_unknown_source_raises(engine):
    with pytest.raises(ValueError):
        pipeline.ingest(engine, "2026-01-01", "2026-01-02", source="nope")

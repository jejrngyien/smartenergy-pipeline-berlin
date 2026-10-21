import pandas as pd

from smartenergy import config, db, pipeline
from smartenergy.dashboard import build_figures, build_kpis, create_app


def test_empty_database_gives_placeholder_figures(engine):
    figs = build_figures(db.read_measurements(engine), db.read_forecasts(engine), days=7)
    assert len(figs) == 3
    assert all(f.layout.annotations for f in figs)
    assert build_kpis(db.read_measurements(engine), db.read_metrics(engine)) == [("Daten", "keine")]


def test_figures_and_kpis_with_data(filled_engine):
    pipeline.train_and_forecast(filled_engine)
    m, f, k = (db.read_measurements(filled_engine), db.read_forecasts(filled_engine),
               db.read_metrics(filled_engine))
    ts_fig, heat_fig, daily_fig = build_figures(m, f, days=14)

    names = {t.name for t in ts_fig.data}
    assert {"Ist-Last", "Prognose (Gradient Boosting)", "Baseline (Vorwoche)"} <= names
    assert heat_fig.data[0].z.shape == (24, 7)
    assert len(daily_fig.data[0].x) >= 13

    titles = [t for t, _ in build_kpis(m, k)]
    assert "Prognosefehler (MAPE)" in titles and "MAE-Gewinn ggü. Naive" in titles


def test_app_layout_and_callback_registered(filled_engine):
    app = create_app(filled_engine)
    ids = {c.id for c in app.layout._traverse() if getattr(c, "id", None)}
    assert {"range", "kpis", "timeseries", "tick"} <= ids
    assert any("heatmap" in key for key in app.callback_map)


def test_forecast_window_follows_last_measurement(filled_engine):
    pipeline.train_and_forecast(filled_engine)
    last = db.read_measurements(filled_engine)["ts"].max()
    fc = db.read_forecasts(filled_engine, since=last - pd.Timedelta(days=1))
    assert (fc["model"] == config.MODEL_ML).sum() == 24

"""Plotly-Dash-Dashboard: Last, Day-Ahead-Prognose, Wochenmuster und Modellgüte.

    python -m smartenergy.dashboard        # http://localhost:8050
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from sqlalchemy.engine import Engine

from . import config, db

COLOR_LOAD = "#1F5C8B"
COLOR_ML = "#E07B00"
COLOR_NAIVE = "#8A8A8A"
WEEKDAYS = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 16, "color": "#666"})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(margin={"t": 30, "b": 10, "l": 10, "r": 10}, template="plotly_white")
    return fig


def latest_metrics(metrics: pd.DataFrame) -> dict[str, dict]:
    """Gütemaße des jüngsten Trainingslaufs je Modell."""
    if metrics.empty:
        return {}
    newest = metrics[metrics["run_at"] == metrics["run_at"].max()]
    return {row.model: row._asdict() for row in newest.itertuples(index=False)}


def build_kpis(measurements: pd.DataFrame, metrics: pd.DataFrame) -> list[tuple[str, str]]:
    """Kennzahlen als (Titel, Wert)."""
    if measurements.empty:
        return [("Daten", "keine")]
    last = measurements.iloc[-1]
    week = measurements[measurements["ts"] > last["ts"] - pd.Timedelta(days=7)]
    kpis = [
        ("Letzte Last", f"{last['load_mw']:.0f} MW"),
        ("Ø Last, 7 Tage", f"{week['load_mw'].mean():.0f} MW"),
    ]
    m = latest_metrics(metrics)
    ml, naive = m.get(config.MODEL_ML), m.get(config.MODEL_NAIVE)
    if ml:
        kpis.append(("Prognosefehler (MAPE)", f"{ml['mape']:.2f} %"))
    if ml and naive:
        gain = (naive["mae"] - ml["mae"]) / naive["mae"] * 100.0
        kpis.append(("MAE-Gewinn ggü. Naive", f"{gain:.0f} %"))
    return kpis


def build_figures(
    measurements: pd.DataFrame, forecasts: pd.DataFrame, days: int
) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Zeitreihe mit Prognose, Heatmap Stunde x Wochentag und Tagesmittel."""
    if measurements.empty:
        msg = "Noch keine Daten. Pipeline ausführen (python -m smartenergy.cli demo)."
        return _empty_figure(msg), _empty_figure(msg), _empty_figure(msg)

    since = measurements["ts"].max() - pd.Timedelta(days=days)
    window = measurements[measurements["ts"] > since]

    ts_fig = go.Figure()
    ts_fig.add_trace(
        go.Scatter(x=window["ts"], y=window["load_mw"], name="Ist-Last",
                   line={"color": COLOR_LOAD, "width": 1.6})
    )
    labels = {config.MODEL_ML: ("Prognose (Gradient Boosting)", COLOR_ML, "solid"),
              config.MODEL_NAIVE: ("Baseline (Vorwoche)", COLOR_NAIVE, "dot")}
    for model, (label, color, dash) in labels.items():
        fc = forecasts[forecasts["model"] == model]
        if not fc.empty:
            ts_fig.add_trace(
                go.Scatter(x=fc["ts"], y=fc["predicted_mw"], name=label,
                           line={"color": color, "width": 2, "dash": dash})
            )
    ts_fig.update_layout(
        title=f"Last und Day-Ahead-Prognose (letzte {days} Tage)",
        yaxis_title="Last (MW)", template="plotly_white",
        legend={"orientation": "h", "y": -0.2}, margin={"t": 50, "b": 40, "l": 60, "r": 20},
    )

    pivot = (
        window.assign(hour=window["ts"].dt.hour, dow=window["ts"].dt.dayofweek)
        .pivot_table(index="hour", columns="dow", values="load_mw", aggfunc="mean")
        .reindex(index=range(24), columns=range(7))
    )
    heat_fig = go.Figure(
        go.Heatmap(z=pivot.to_numpy(), x=WEEKDAYS, y=list(range(24)),
                   colorscale="Blues", colorbar={"title": "MW"})
    )
    heat_fig.update_layout(
        title="Ø Last nach Stunde und Wochentag", yaxis_title="Stunde (UTC)",
        template="plotly_white", margin={"t": 50, "b": 40, "l": 60, "r": 20},
    )

    daily = window.set_index("ts")["load_mw"].resample("D").mean().dropna()
    daily_fig = go.Figure(go.Bar(x=daily.index, y=daily.to_numpy(), marker_color=COLOR_LOAD))
    daily_fig.update_layout(
        title="Tagesmittel der Last", yaxis_title="Ø Last (MW)", template="plotly_white",
        margin={"t": 50, "b": 40, "l": 60, "r": 20},
    )
    return ts_fig, heat_fig, daily_fig


def _kpi_cards(kpis: list[tuple[str, str]]) -> list:
    return [
        html.Div(
            [html.Div(title, style={"fontSize": "0.8rem", "color": "#666"}),
             html.Div(value, style={"fontSize": "1.5rem", "fontWeight": 600, "color": COLOR_LOAD})],
            style={"padding": "12px 18px", "border": "1px solid #dde3ea", "borderRadius": "8px",
                   "background": "#f6f9fc", "minWidth": "170px"},
        )
        for title, value in kpis
    ]


def create_app(engine: Engine | None = None) -> Dash:
    engine = engine or db.get_engine()
    app = Dash(__name__, title="SmartEnergy Pipeline Berlin")

    app.layout = html.Div(
        [
            html.H2("SmartEnergy Pipeline Berlin", style={"color": COLOR_LOAD, "marginBottom": 0}),
            html.Div("Stromlast und Day-Ahead-Prognose (synthetische Berliner Daten)",
                     style={"color": "#666", "marginBottom": "16px"}),
            html.Div(
                [
                    html.Label("Zeitraum "),
                    dcc.Dropdown(
                        id="range",
                        options=[{"label": f"{d} Tage", "value": d} for d in (3, 7, 14, 30, 90)],
                        value=14, clearable=False, style={"width": "160px"},
                    ),
                ],
                style={"display": "flex", "gap": "10px", "alignItems": "center"},
            ),
            html.Div(id="kpis", style={"display": "flex", "gap": "12px", "margin": "16px 0",
                                       "flexWrap": "wrap"}),
            dcc.Graph(id="timeseries"),
            html.Div(
                [dcc.Graph(id="heatmap", style={"flex": 1}), dcc.Graph(id="daily", style={"flex": 1})],
                style={"display": "flex", "gap": "12px", "flexWrap": "wrap"},
            ),
            dcc.Interval(id="tick", interval=60_000, n_intervals=0),
        ],
        style={"maxWidth": "1200px", "margin": "0 auto", "padding": "20px",
               "fontFamily": "Calibri, Helvetica, Arial, sans-serif"},
    )

    @app.callback(
        Output("kpis", "children"),
        Output("timeseries", "figure"),
        Output("heatmap", "figure"),
        Output("daily", "figure"),
        Input("range", "value"),
        Input("tick", "n_intervals"),
    )
    def refresh(days, _):
        measurements = db.read_measurements(engine)
        since = measurements["ts"].max() - pd.Timedelta(days=days) if not measurements.empty else None
        forecasts = db.read_forecasts(engine, since=since)
        metrics = db.read_metrics(engine)
        figs = build_figures(measurements, forecasts, days)
        return (_kpi_cards(build_kpis(measurements, metrics)), *figs)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.getenv("PORT", "8050")), debug=False)

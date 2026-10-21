"""Training, Bewertung und Day-Ahead-Prognose.

Verglichen wird ein Gradient-Boosting-Modell gegen eine saisonale Naive-Baseline
(gleiche Stunde derselben Woche, `lag_168`). Bewertet wird zeitlich getrennt: Die letzten
`test_days` Tage sind Testdaten, vorher wird trainiert. Für den Produktivbetrieb wird das
Modell anschließend auf allen Daten neu angepasst.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config
from .features import FEATURES, make_features

MIN_TRAIN_ROWS = 24 * 30


@dataclass
class Metrics:
    model: str
    mae: float
    rmse: float
    mape: float
    n_test: int

    def as_dict(self) -> dict:
        return asdict(self)


def compute_metrics(name: str, y_true, y_pred) -> Metrics:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return Metrics(
        model=name,
        mae=float(np.mean(np.abs(err))),
        rmse=float(np.sqrt(np.mean(err**2))),
        mape=float(np.mean(np.abs(err) / y_true) * 100.0),
        n_test=int(len(y_true)),
    )


def _new_model(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=seed
    )


def train_and_evaluate(
    history: pd.DataFrame, test_days: int = 14, seed: int = 0
) -> tuple[HistGradientBoostingRegressor, list[Metrics]]:
    """Bewertet ML-Modell und Baseline zeitlich getrennt und liefert ein auf allen Daten trainiertes Modell."""
    feats = make_features(history).dropna(subset=["load_mw", "lag_168", "temperature_c"])
    split = feats["ts"].max() - pd.Timedelta(days=test_days)
    train, test = feats[feats["ts"] <= split], feats[feats["ts"] > split]
    if len(train) < MIN_TRAIN_ROWS or test.empty:
        raise ValueError(
            f"Zu wenig Daten: {len(train)} Trainingszeilen (mindestens {MIN_TRAIN_ROWS}) "
            f"und {len(test)} Testzeilen."
        )

    probe = _new_model(seed).fit(train[FEATURES], train["load_mw"])
    metrics = [
        compute_metrics(config.MODEL_NAIVE, test["load_mw"], test["lag_168"]),
        compute_metrics(config.MODEL_ML, test["load_mw"], probe.predict(test[FEATURES])),
    ]
    final = _new_model(seed).fit(feats[FEATURES], feats["load_mw"])
    return final, metrics


def forecast_next_24h(
    model: HistGradientBoostingRegressor,
    history: pd.DataFrame,
    future_temperature: pd.DataFrame,
) -> pd.DataFrame:
    """Prognose für die 24 Stunden nach dem letzten Messwert.

    `future_temperature` braucht die Spalten `ts` und `temperature_c` für genau diese 24 Stunden.
    Rückgabe: `ts`, `predicted_mw` (ML-Modell) und `naive_mw` (Baseline).
    """
    last = history["ts"].max()
    idx = pd.date_range(last + pd.Timedelta(hours=1), periods=24, freq="h")
    future = pd.DataFrame({"ts": idx, "load_mw": np.nan}).merge(
        future_temperature[["ts", "temperature_c"]], on="ts", how="left"
    )
    if future["temperature_c"].isna().any():
        raise ValueError("Temperaturvorhersage deckt nicht alle 24 Prognosestunden ab.")

    full = pd.concat([history[["ts", "load_mw", "temperature_c"]], future], ignore_index=True)
    feats = make_features(full)
    rows = feats[feats["ts"].isin(idx)].reset_index(drop=True)
    return pd.DataFrame(
        {
            "ts": rows["ts"],
            "predicted_mw": model.predict(rows[FEATURES]).round(2),
            "naive_mw": rows["lag_168"].round(2),
        }
    )

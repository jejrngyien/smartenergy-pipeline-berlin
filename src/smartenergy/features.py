"""Feature Engineering für die Day-Ahead-Prognose (24 Stunden Vorlauf).

Alle Lag-Features haben mindestens 24 Stunden Abstand. Dadurch lässt sich jede Stunde des
Folgetages ohne rekursive Vorhersage berechnen und es gibt kein Informationsleck aus der
Zukunft. Die Temperatur gilt als bekannt (in Produktion: Wettervorhersage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "hour",
    "dow",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "temperature_c",
    "temp_heating",
    "temp_cooling",
    "lag_24",
    "lag_168",
    "roll_mean_24",
]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Erzeugt Features aus einem Frame mit `ts`, `load_mw`, `temperature_c`.

    Lücken im Stundenraster werden als NaN eingefügt, damit Lags zeitlich korrekt bleiben.
    """
    out = (
        df.sort_values("ts")
        .drop_duplicates("ts")
        .set_index("ts")
        .asfreq("h")
        .rename_axis("ts")
        .reset_index()
    )
    ts = out["ts"]
    out["hour"] = ts.dt.hour
    out["dow"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    doy = ts.dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["temp_heating"] = (15.0 - out["temperature_c"]).clip(lower=0)
    out["temp_cooling"] = (out["temperature_c"] - 22.0).clip(lower=0)
    out["lag_24"] = out["load_mw"].shift(24)
    out["lag_168"] = out["load_mw"].shift(168)
    out["roll_mean_24"] = out["lag_24"].rolling(24, min_periods=12).mean()
    return out

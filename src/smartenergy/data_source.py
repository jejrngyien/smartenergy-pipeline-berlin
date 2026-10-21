"""Datenquellen: synthetische Berliner Lastdaten und ein CSV-Adapter (z. B. SMARD-Export).

Die synthetischen Daten sind bewusst deterministisch pro Zeitstempel: Dieselbe Stunde
liefert immer denselben Wert, egal ob sie per Bootstrap oder per Tagesintervall geladen
wird. Das macht die Ingestion idempotent und Backfills reproduzierbar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["ts", "load_mw", "temperature_c"]


def to_naive_utc(value) -> pd.Timestamp:
    """Wandelt einen Zeitstempel in UTC ohne Zeitzone um (Format der Datenbank)."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def hourly_index(start, end) -> pd.DatetimeIndex:
    """Stündlicher Index von `start` (inklusive) bis `end` (exklusive)."""
    start, end = to_naive_utc(start).floor("h"), to_naive_utc(end).floor("h")
    if end <= start:  # pandas liefert bei start == end sonst einen Eintrag
        return pd.DatetimeIndex([], name=None)
    return pd.date_range(start, end, freq="h", inclusive="left")


def _uniform(keys: np.ndarray, salt: int) -> np.ndarray:
    """Deterministische Pseudo-Zufallszahlen in (0, 1) pro ganzzahligem Schlüssel."""
    with np.errstate(over="ignore"):
        x = keys.astype(np.uint64) * np.uint64(6364136223846793005) + np.uint64(salt)
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xFF51AFD7ED558CCD)
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xC4CEB9FE1A85EC53)
        x ^= x >> np.uint64(33)
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def _normal(keys: np.ndarray, salt: int) -> np.ndarray:
    """Standardnormalverteilte Werte pro Schlüssel (Box-Muller)."""
    u1, u2 = _uniform(keys, salt), _uniform(keys, salt + 7919)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def generate_synthetic(start, end, seed: int = 42) -> pd.DataFrame:
    """Erzeugt stündliche Last (MW) und Temperatur (°C) mit Berliner Tages-, Wochen- und Jahresmuster.

    Modell: Grundlast x Tagesprofil (Morgen- und Abendspitze, Nachtsenke) x Wochentagsfaktor
    x Jahreszeit x Temperatureffekt (Heizen unter 15 °C, Kühlen über 22 °C) x Rauschen.
    """
    idx = hourly_index(start, end)
    if len(idx) == 0:
        return pd.DataFrame(columns=COLUMNS).astype({"ts": "datetime64[ns]"})

    hours = idx.hour.to_numpy().astype(float)
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy().astype(float)
    hour_key = ((idx - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy()
    day_key = hour_key // 24

    # Temperatur: Jahresgang (Maximum Mitte Juli), Tagesgang (Maximum 15 Uhr),
    # persistente Tagesabweichung (Wetterlage) plus kleines Stundenrauschen.
    annual = 10.0 + 10.5 * np.cos(2 * np.pi * (doy - 200) / 365.0)
    daily = 3.5 * np.cos(2 * np.pi * (hours - 15) / 24.0)
    weather = 3.0 * _normal(day_key, seed * 31 + 1)
    temperature = annual + daily + weather + 0.4 * _normal(hour_key, seed * 31 + 2)

    # Tagesprofil
    shape = (
        1.0
        + 0.13 * np.exp(-(((hours - 8.5) / 2.6) ** 2))
        + 0.19 * np.exp(-(((hours - 18.5) / 2.6) ** 2))
        - 0.11 * np.exp(-(((hours - 3.5) / 3.2) ** 2))
    )
    weekly = np.select([dow == 5, dow == 6], [0.93, 0.88], default=1.0)
    seasonal = 1.0 + 0.08 * np.cos(2 * np.pi * (doy - 15) / 365.0)
    heating = 0.012 * np.clip(15.0 - temperature, 0, None)
    cooling = 0.006 * np.clip(temperature - 22.0, 0, None)
    noise = 0.015 * _normal(hour_key, seed * 31 + 3)

    load = 1100.0 * shape * weekly * seasonal * (1.0 + heating + cooling) * (1.0 + noise)
    return pd.DataFrame(
        {"ts": idx, "load_mw": load.round(2), "temperature_c": temperature.round(2)}
    )


def load_csv(
    path: str,
    timestamp_col: str = "timestamp",
    load_col: str = "load_mw",
    temperature_col: str | None = "temperature_c",
    sep: str = ",",
) -> pd.DataFrame:
    """Liest eine CSV (z. B. SMARD-Export) und gibt stündliche Werte im Standardformat zurück.

    Zeitstempel ohne Zeitzone werden als UTC interpretiert. Viertelstundenwerte werden
    zu Stundenmittelwerten aggregiert. Fehlt die Temperaturspalte, bleibt sie leer.
    """
    raw = pd.read_csv(path, sep=sep)
    ts = pd.to_datetime(raw[timestamp_col], utc=True).dt.tz_localize(None)
    out = pd.DataFrame({"ts": ts, "load_mw": pd.to_numeric(raw[load_col], errors="coerce")})
    if temperature_col and temperature_col in raw.columns:
        out["temperature_c"] = pd.to_numeric(raw[temperature_col], errors="coerce")
    else:
        out["temperature_c"] = np.nan
    hourly = (
        out.dropna(subset=["load_mw"])
        .set_index("ts")
        .resample("h")
        .mean()
        .dropna(subset=["load_mw"])
        .reset_index()
    )
    return hourly[COLUMNS]

"""Zentrale Konfiguration über Umgebungsvariablen."""

import os

# Lokal ohne Docker läuft alles gegen SQLite; im Compose-Setup gegen TimescaleDB.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///smartenergy.db")

# Name der Modelle, wie sie in den Tabellen `forecasts` und `model_metrics` stehen.
MODEL_ML = "hist_gradient_boosting"
MODEL_NAIVE = "seasonal_naive_168h"

# Zufallsbasis für die synthetischen Daten (macht Läufe reproduzierbar).
SYNTHETIC_SEED = int(os.getenv("SYNTHETIC_SEED", "42"))

# Wie viele Tage Historie beim ersten Start geladen werden.
BOOTSTRAP_DAYS = int(os.getenv("BOOTSTRAP_DAYS", "730"))

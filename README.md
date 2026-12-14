# SmartEnergy Pipeline Berlin

Datenpipeline und Day-Ahead-Lastprognose für den Berliner Strombedarf: **Airflow** orchestriert die tägliche Ingestion, **TimescaleDB** speichert die Zeitreihen, ein **Gradient-Boosting-Modell** (scikit-learn) prognostiziert die nächsten 24 Stunden, und ein **Plotly-Dash-Dashboard** zeigt Last, Prognose und Modellgüte.

> **Hinweis zu den Daten:** Das Projekt erzeugt standardmäßig *synthetische* Last- und Temperaturdaten mit Berliner Tages-, Wochen- und Jahresmuster. Die Gütemaße unten gelten deshalb nur für diese Daten und sagen nichts über reale Lastprognosen aus. Für echte Daten gibt es einen CSV-Adapter (z. B. SMARD-Export), siehe [Eigene Daten](#eigene-daten).

## Architektur

```
                 ┌──────────────────────── Airflow (täglich) ────────────────────────┐
                 │                                                                   │
 Datenquelle ──► init_db ──► bootstrap ──► ingest_interval ──► train_and_forecast     │
 (synthetisch /              (einmalig)    (Upsert, idempotent)  (Training, Bewertung, │
  CSV)                                                            24-h-Prognose)      │
                 └───────────────────────────────┬───────────────────────────────────┘
                                                 ▼
                              TimescaleDB:  measurements (Hypertable)
                                            forecasts
                                            model_metrics
                                                 ▼
                                      Plotly Dash (Port 8050)
```

## Schnellstart

### Ohne Docker (SQLite)

```bash
pip install -e ".[dev]"
python -m smartenergy.cli demo      # Bootstrap (2 Jahre), Training, Prognose
python -m smartenergy.dashboard     # http://localhost:8050
pytest -q                           # 22 Tests (+7 mit PySpark)
```

### Mit Docker (TimescaleDB + Airflow + Dashboard)

```bash
docker compose up --build
```

| Dienst | URL | Hinweis |
|---|---|---|
| Airflow | http://localhost:8080 | Zugangsdaten von `airflow standalone` stehen im Log. DAG `smartenergy_daily` aktivieren und einmal manuell starten. |
| Dashboard | http://localhost:8050 | Zeigt Daten, sobald der DAG einmal gelaufen ist. |
| TimescaleDB | localhost:5432 | Nutzer/Passwort/DB: `smart` / `smart` / `smartenergy` |

Alternativ ohne Airflow gegen die Datenbank im Container:
`docker compose run --rm dashboard python -m smartenergy.cli demo`

## Wie das Modell arbeitet

- **Ziel:** Last der nächsten 24 Stunden (Day-Ahead), stündlich.
- **Features:** Stunde, Wochentag, Monat, Wochenende, zyklische Kodierung von Stunde und Jahrestag, Temperatur (Heiz- und Kühlanteil getrennt), Last vor 24 h, Last vor 168 h, gleitender Mittelwert der letzten 24 h.
- **Kein Informationsleck:** Alle Lags haben mindestens 24 Stunden Abstand. Jede Stunde des Folgetags wird direkt berechnet, ohne rekursive Vorhersage. Die Temperatur gilt als bekannt (in Produktion wäre das eine Wettervorhersage; hier ein synthetischer Platzhalter).
- **Bewertung:** Zeitlich getrennt, die letzten 14 Tage sind Testdaten. Verglichen wird gegen eine saisonale Naive-Baseline (gleiche Stunde der Vorwoche).
- **Produktivmodell:** Nach der Bewertung wird auf allen Daten neu trainiert.

### Beispiellauf (21.10.2026, 2 Jahre synthetische Historie, 14 Tage Test)

| Modell | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| Naive (Vorwoche) | 50,0 | 61,2 | 4,24 % |
| Gradient Boosting | 16,2 | 20,2 | 1,39 % |

Der Vorsprung kommt vor allem vom Temperatureffekt, den die Baseline nicht kennt. Er ist hier groß, weil die synthetischen Daten sauber und regelmäßig sind. Bei realen Daten (Feiertage, Wetterfehler, Ausreißer) wird der Abstand kleiner ausfallen.

## Design-Entscheidungen

- **Idempotenz:** Ingestion schreibt per `INSERT ... ON CONFLICT DO UPDATE`. Wiederholte Läufe und Backfills erzeugen keine Duplikate.
- **Reproduzierbare Daten:** Der Generator ist pro Zeitstempel deterministisch. Dieselbe Stunde liefert immer denselben Wert, egal ob per Bootstrap oder Tagesintervall geladen.
- **TimescaleDB mit Fallback:** Auf PostgreSQL wird `measurements` zur Hypertable. Auf SQLite (lokal, Tests) läuft dasselbe Schema als normale Tabelle.
- **Kompatibel mit Airflow 2.x:** Der Code läuft mit SQLAlchemy 1.4 (Airflow 2.x) und 2.x. Auf beiden Versionen laufen die Tests.
- **Fachlogik getrennt vom Orchestrator:** Der DAG ruft nur Funktionen aus `smartenergy.pipeline` auf. Dieselben Schritte laufen über die CLI und in den Tests.

## Projektstruktur

```
dags/smartenergy_daily.py     Airflow-DAG (TaskFlow API)
src/smartenergy/
  data_source.py              synthetischer Generator, CSV-Adapter
  db.py                       Schema, Hypertable, Upserts, Lesezugriffe
  features.py                 Feature Engineering
  model.py                    Training, Bewertung, 24-h-Prognose
  pipeline.py                 Pipeline-Schritte (Ingestion, Bootstrap, Prognose)
  dashboard.py                Plotly-Dash-App
  cli.py                      Kommandozeile
  lakehouse.py                Bronze/Silver/Gold-Logik für Databricks (PySpark)
databricks/                   Notebooks (Bronze, Silver, Gold) und SQL für Dashboards
databricks.yml                Databricks Asset Bundle (täglicher Job)
tests/                        29 Tests (pytest; 7 davon mit PySpark)
docker-compose.yml            TimescaleDB, Airflow, Dashboard
```

## Databricks-Variante (Lakehouse)

Dieselbe Pipeline läuft zusätzlich auf **Databricks** (ausgelegt für die kostenlose Free Edition, nur Serverless). Statt TimescaleDB liegen die Daten als **Delta-Tabellen** im Unity Catalog, aufgeteilt nach der Medallion-Architektur:

```
 Quelle ──► bronze_measurements ──► silver_measurements ──► gold_forecasts
 (synth./     Rohdaten, nur          1 Wert pro Stunde,       gold_model_metrics
  CSV)        anhängen, mit          Qualitätsregeln,         gold_daily_load
              _batch_id              MERGE (idempotent)
                                          │
                                          ├──► silver_quarantine  (verletzte Regeln je Zeile)
                                          └──► dq_runs            (Kennzahlen je Lauf, Abbruch unter 95 % gültig)
```

| Schritt | Airflow-Variante | Databricks-Variante |
|---|---|---|
| Orchestrierung | DAG `smartenergy_daily` | Job mit 3 Notebook-Tasks (`databricks.yml`, Asset Bundle) |
| Speicher | TimescaleDB-Hypertable | Delta-Tabellen im Unity Catalog |
| Idempotenz | `INSERT ... ON CONFLICT` | `MERGE INTO` |
| Datenqualität | Upsert verhindert Duplikate | Deduplizierung, Regeln, Quarantäne, Lückenprüfung, Qualitätsschwelle |
| Modell | `smartenergy.model` | derselbe Code, unverändert |
| Auswertung | Plotly Dash | SQL-Abfragen (`databricks/sql/`) für AI/BI-Dashboard oder Power BI |

Die Fachlogik steckt in `src/smartenergy/lakehouse.py` und ist mit lokalem PySpark getestet (`pip install -e ".[dev,spark]"`, `pytest tests/test_lakehouse.py`). Die Notebooks rufen sie nur auf.

**Einrichten:**
1. Kostenloses Konto in der Databricks Free Edition anlegen.
2. *Workspace → Create → Git folder* und dieses Repo verbinden.
3. `databricks/01_bronze_ingest.py` öffnen und mit `inject_issues = true` laufen lassen, danach `02_silver_clean.py` und `03_gold_forecast.py`.
4. Für den täglichen Lauf: Job aus `databricks.yml` deployen (`databricks bundle deploy`) oder in der Oberfläche anlegen.

Mit `inject_issues = true` baut Bronze absichtlich doppelte Zeitstempel, negative Lastwerte und eine Lücke ein. In `dq_runs` und `silver_quarantine` sieht man dann, was Silver erkannt und aussortiert hat.

## Eigene Daten

```bash
python -m smartenergy.cli ingest --source csv --csv-path smard.csv \
    --start 2025-01-01 --end 2026-01-01
```

Der CSV-Adapter erwartet die Spalten `timestamp` und `load_mw` (optional `temperature_c`), interpretiert Zeitstempel ohne Zeitzone als UTC und aggregiert Viertelstundenwerte zu Stundenmittelwerten. Spaltennamen lassen sich in `data_source.load_csv` anpassen. Fehlt die Temperatur, muss sie ergänzt werden, weil das Modell sie nutzt.

## Mögliche nächste Schritte

- Echte Daten: SMARD-Last und Wetter von Open-Meteo statt synthetischer Werte
- Feiertagskalender als zusätzliche Features
- Quantilsprognosen für Unsicherheitsbänder
- Modellversionierung und Experiment-Tracking mit MLflow (in Databricks bereits integriert)
- Databricks: inkrementelle Verarbeitung von Bronze (Auto Loader oder Change Data Feed) statt Vollscan

## Lizenz

MIT, siehe [LICENSE](LICENSE).

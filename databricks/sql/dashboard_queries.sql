-- Abfragen für ein Databricks-AI/BI-Dashboard oder Power BI (über das SQL-Warehouse).

-- Last der letzten 14 Tage und Prognose der nächsten 24 Stunden
SELECT ts, load_mw AS value, 'Messung' AS series
FROM workspace.smartenergy.silver_measurements
WHERE ts >= (SELECT max(ts) FROM workspace.smartenergy.silver_measurements) - INTERVAL 14 DAYS
UNION ALL
SELECT ts, predicted_mw, model
FROM workspace.smartenergy.gold_forecasts
WHERE ts > (SELECT max(ts) FROM workspace.smartenergy.silver_measurements)
ORDER BY ts;

-- Modellgüte im Zeitverlauf
SELECT run_at, model, round(mape, 2) AS mape_pct, round(mae, 1) AS mae_mw
FROM workspace.smartenergy.gold_model_metrics
ORDER BY run_at DESC, model;

-- Datenqualität je Lauf
SELECT run_at, bronze_rows, duplicates, rejected_rows, missing_hours,
       round(valid_ratio * 100, 2) AS valid_pct
FROM workspace.smartenergy.dq_runs
ORDER BY run_at DESC;

-- Welche Regeln schlagen am häufigsten an?
SELECT rule, count(*) AS n
FROM workspace.smartenergy.silver_quarantine
LATERAL VIEW explode(_failed_rules) r AS rule
GROUP BY rule
ORDER BY n DESC;

"""Kommandozeile, um die Pipeline ohne Airflow auszuführen.

    python -m smartenergy.cli demo          # init + Bootstrap + Training + Prognose
    python -m smartenergy.cli ingest --start 2026-01-01 --end 2026-01-02
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from . import config, db, pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="smartenergy")
    parser.add_argument("--database-url", default=config.DATABASE_URL)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Tabellen (und Hypertable) anlegen")
    sub.add_parser("demo", help="init, Bootstrap bis jetzt, Training und Prognose")
    sub.add_parser("forecast", help="Training und Prognose der nächsten 24 Stunden")

    ing = sub.add_parser("ingest", help="Stundenwerte im Intervall [start, end) laden")
    ing.add_argument("--start", required=True)
    ing.add_argument("--end", required=True)
    ing.add_argument("--source", choices=["synthetic", "csv"], default="synthetic")
    ing.add_argument("--csv-path")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    engine = db.get_engine(args.database_url)

    if args.command == "init":
        db.init_db(engine)
    elif args.command == "ingest":
        db.init_db(engine)
        pipeline.ingest(engine, args.start, args.end, args.source, args.csv_path)
    elif args.command in {"demo", "forecast"}:
        db.init_db(engine)
        if args.command == "demo":
            now = pd.Timestamp.now("UTC").floor("h")
            pipeline.bootstrap_if_empty(engine, now)
        result = pipeline.train_and_forecast(engine)
        for m in result["metrics"]:
            print(f"{m.model:26s} MAE {m.mae:7.2f} MW  RMSE {m.rmse:7.2f} MW  MAPE {m.mape:5.2f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

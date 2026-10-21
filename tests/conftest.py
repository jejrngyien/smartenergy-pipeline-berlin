import pandas as pd
import pytest

from smartenergy import db, pipeline

END = pd.Timestamp("2026-06-01")


@pytest.fixture()
def engine(tmp_path):
    eng = db.get_engine(f"sqlite:///{tmp_path / 'test.db'}")
    db.init_db(eng)
    return eng


@pytest.fixture()
def filled_engine(engine):
    """Datenbank mit 120 Tagen synthetischer Historie."""
    pipeline.bootstrap_if_empty(engine, END, days=120)
    return engine

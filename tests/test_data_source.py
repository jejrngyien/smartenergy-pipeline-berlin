import numpy as np
import pandas as pd

from smartenergy.data_source import generate_synthetic, load_csv


def test_hourly_grid_and_bounds():
    df = generate_synthetic("2026-01-01", "2026-01-08")
    assert len(df) == 7 * 24
    assert df["ts"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert df["load_mw"].between(500, 2000).all()
    assert df["temperature_c"].between(-25, 45).all()


def test_deterministic_per_timestamp():
    """Dieselbe Stunde liefert unabhängig vom Abfragefenster denselben Wert."""
    full = generate_synthetic("2026-03-01", "2026-03-10").set_index("ts")
    part = generate_synthetic("2026-03-04", "2026-03-06").set_index("ts")
    pd.testing.assert_frame_equal(full.loc[part.index], part)


def test_different_seed_changes_values():
    a = generate_synthetic("2026-03-01", "2026-03-03", seed=1)["load_mw"]
    b = generate_synthetic("2026-03-01", "2026-03-03", seed=2)["load_mw"]
    assert not np.allclose(a, b)


def test_weekend_lower_than_weekday():
    df = generate_synthetic("2026-02-02", "2026-03-02")  # volle Wochen
    by_dow = df.groupby(df["ts"].dt.dayofweek)["load_mw"].mean()
    assert by_dow[6] < by_dow[:5].mean()


def test_empty_interval():
    assert generate_synthetic("2026-01-01", "2026-01-01").empty


def test_load_csv_aggregates_quarter_hours(tmp_path):
    path = tmp_path / "smard.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=8, freq="15min"),
            "load_mw": [100, 110, 120, 130, 200, 200, 200, 200],
        }
    ).to_csv(path, index=False)
    df = load_csv(str(path))
    assert df["load_mw"].tolist() == [115.0, 200.0]
    assert df["temperature_c"].isna().all()

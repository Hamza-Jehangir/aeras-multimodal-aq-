from pathlib import Path
import pandas as pd
import pytest
import yaml

DATA_PATH = Path("data/processed/clean_tabular.parquet")
CONFIG_PATH = Path("configs/config.yaml")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    assert DATA_PATH.exists(), f"Missing consolidated dataset at {DATA_PATH}"
    return pd.read_parquet(DATA_PATH)


@pytest.fixture(scope="module")
def expected_cities() -> set[str]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return set(cfg["cities"].keys())


def test_all_cities_present(df: pd.DataFrame, expected_cities: set[str]) -> None:
    assert set(df["city"].unique()) == expected_cities


def test_no_duplicate_city_dates(df: pd.DataFrame) -> None:
    assert df.duplicated(subset=["city", "date"]).sum() == 0


def test_no_null_core_features(df: pd.DataFrame) -> None:
    core_cols = ["pm2_5_mean", "temp_mean", "humidity_mean", "wind_speed_mean", "blh_mean"]
    assert df[core_cols].isna().sum().sum() == 0


def test_physical_bounds(df: pd.DataFrame) -> None:
    assert (df["pm2_5_mean"] >= 0).all()
    assert ((df["humidity_mean"] >= 0) & (df["humidity_mean"] <= 100)).all()
    assert (df["wind_speed_mean"] >= 0).all()
    assert (df["blh_mean"] > 0).all()
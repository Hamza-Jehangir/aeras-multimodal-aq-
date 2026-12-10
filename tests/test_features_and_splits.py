from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.features.build_features import HOLDOUT_CITIES

FEATURES_PATH = Path("data/processed/features_tabular.parquet")


@pytest.fixture(scope="module")
def feat_df() -> pd.DataFrame:
    assert FEATURES_PATH.exists(), f"Missing {FEATURES_PATH}; run python -m src.features.build_features first."
    return pd.read_parquet(FEATURES_PATH)


def test_no_spatial_leakage(feat_df: pd.DataFrame) -> None:
    non_holdout = feat_df[feat_df["split"] != "holdout_spatial"]
    assert set(non_holdout["city"].unique()).isdisjoint(HOLDOUT_CITIES)

    holdout = feat_df[feat_df["split"] == "holdout_spatial"]
    assert set(holdout["city"].unique()) == HOLDOUT_CITIES


def test_strict_temporal_ordering(feat_df: pd.DataFrame) -> None:
    train_max_year = feat_df.loc[feat_df["split"] == "train", "date"].dt.year.max()
    val_years = set(feat_df.loc[feat_df["split"] == "val_temporal", "date"].dt.year.unique())
    test_min_year = feat_df.loc[feat_df["split"] == "test_temporal", "date"].dt.year.min()

    assert train_max_year <= 2024
    assert val_years == {2025}
    assert test_min_year >= 2026


def test_satellite_summary_features_finite(feat_df: pd.DataFrame) -> None:
    sat_cols = ["sat_ndvi_mean", "sat_ndbi_mean", "sat_urban_veg_ratio"]
    for col in sat_cols:
        assert col in feat_df.columns
        assert np.isfinite(feat_df[col]).all()
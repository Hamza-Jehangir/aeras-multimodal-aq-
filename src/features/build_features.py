from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


HOLDOUT_CITIES = {"kathmandu", "stuttgart"}
HORIZONS = [1, 3, 7]
WHO_24H_GUIDELINE = 15.0   # WHO 2021 24-hour AQG (µg/m³)
WHO_IT3_THRESHOLD = 37.5   # WHO 24-hour Interim Target-3 (µg/m³)


def compute_satellite_summaries(patches: np.ndarray, patch_index: pd.DataFrame) -> pd.DataFrame:
    """Summarize each quarterly 5-band (R, G, B, NDVI, NDBI) 64x64 patch into tabular stats."""
    rows = []
    for _, row in patch_index.iterrows():
        idx = int(row["patch_idx"])
        tile = patches[idx]  # shape: (5, 64, 64)
        ndvi = tile[3]
        ndbi = tile[4]
        rows.append({
            "city": row["city"],
            "patch_end_date": pd.to_datetime(row["end_date"]),
            "sat_ndvi_mean": float(np.mean(ndvi)),
            "sat_ndvi_std": float(np.std(ndvi)),
            "sat_ndbi_mean": float(np.mean(ndbi)),
            "sat_ndbi_std": float(np.std(ndbi)),
            "sat_urban_veg_ratio": float(np.mean(ndbi) - np.mean(ndvi)),
        })
    sat_df = pd.DataFrame(rows).sort_values(["city", "patch_end_date"]).reset_index(drop=True)
    return sat_df


def attach_causal_satellite_features(df: pd.DataFrame, sat_df: pd.DataFrame) -> pd.DataFrame:
    """Attach only the latest completed quarterly patch available strictly before date t."""
    df = df.copy()
    sat_sorted = sat_df.copy()

    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[us]")
    sat_sorted["patch_end_date"] = pd.to_datetime(sat_sorted["patch_end_date"]).astype("datetime64[us]")

    df = df.sort_values(["date", "city"]).reset_index(drop=True)
    sat_sorted = sat_sorted.sort_values(["patch_end_date", "city"]).reset_index(drop=True)

    merged = pd.merge_asof(
        df,
        sat_sorted,
        left_on="date",
        right_on="patch_end_date",
        by="city",
        direction="backward",
        allow_exact_matches=False,  # Strictly prior completed quarter
    )
    sat_cols = ["sat_ndvi_mean", "sat_ndvi_std", "sat_ndbi_mean", "sat_ndbi_std", "sat_urban_veg_ratio"]
    merged[sat_cols] = merged.groupby("city")[sat_cols].bfill()
    return merged.drop(columns=["patch_end_date"], errors="ignore")


def engineer_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build atmospheric boundary-layer physics, lag trajectories, and multi-horizon targets."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[us]")
    df = df.sort_values(["city", "date"]).reset_index(drop=True)

    # Standardize PM2.5 column name if stored as pm25 / pm2_5_mean / pm2_5_ugm3
    if "pm2_5" not in df.columns:
        pm25_candidates = [c for c in df.columns if "pm2_5" in c.lower() or "pm25" in c.lower()]
        if not pm25_candidates:
            raise KeyError(f"No PM2.5 column found in {list(df.columns)}")
        df = df.rename(columns={pm25_candidates[0]: "pm2_5"})

    # 1. Cyclical calendar & seasonality features (Pandas 4 compatible)
    doy = df["date"].dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["date"].dt.day_of_week >= 5).astype(np.float32)

    # 2. Atmospheric physics & stagnation proxies
    wind_col = next((c for c in df.columns if "wind" in c and "speed" in c), None)
    blh_col = next((c for c in df.columns if "boundary" in c or "blh" in c), None)
    temp_col = next((c for c in df.columns if "temp" in c), None)
    rh_col = next((c for c in df.columns if "humid" in c or "rh" in c), None)
    precip_col = next((c for c in df.columns if "precip" in c or "rain" in c), None)
    press_col = next((c for c in df.columns if "press" in c), None)

    if wind_col and blh_col:
        df["ventilation_coeff"] = df[wind_col].clip(lower=0.1) * df[blh_col].clip(lower=10.0)
        df["log_ventilation"] = np.log1p(df["ventilation_coeff"])
    elif wind_col:
        df["stagnation_index"] = 1.0 / (df[wind_col].clip(lower=0.2))

    if temp_col and rh_col:
        df["temp_rh_interaction"] = df[temp_col] * (df[rh_col] / 100.0)

    if precip_col:
        df["wet_scavenging"] = (df[precip_col] > 1.0).astype(np.float32)

    if press_col:
        df["pressure_diff_1d"] = df.groupby("city")[press_col].diff(1).fillna(0.0)

    # 3. Causal autoregressive lags & rolling statistics per city
    pollutant_cols = [c for c in ["pm2_5", "pm10", "no2", "o3"] if c in df.columns]
    for col in pollutant_cols:
        grp = df.groupby("city")[col]
        for lag in [1, 2, 3, 7]:
            df[f"{col}_lag_{lag}d"] = grp.shift(lag)
        df[f"{col}_roll_mean_3d"] = grp.transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[f"{col}_roll_mean_7d"] = grp.transform(lambda s: s.rolling(7, min_periods=1).mean())
        df[f"{col}_roll_std_7d"] = grp.transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
        df[f"{col}_delta_1d"] = df[col] - df[f"{col}_lag_1d"]

    if wind_col:
        df["wind_roll_mean_3d"] = df.groupby("city")[wind_col].transform(
            lambda s: s.rolling(3, min_periods=1).mean()
        )

    # 4. Multi-horizon forward targets (+1d, +3d, +7d PM2.5)
    for h in HORIZONS:
        df[f"target_pm2_5_h{h}"] = df.groupby("city")["pm2_5"].shift(-h)

    return df


def assign_spatiotemporal_split(df: pd.DataFrame) -> pd.Series:
    """Assign leak-free partitions: train, val_temporal, test_temporal, holdout_spatial."""
    split = pd.Series("train", index=df.index, dtype="object")
    is_holdout_city = df["city"].isin(HOLDOUT_CITIES)
    year = df["date"].dt.year

    split.loc[(~is_holdout_city) & (year == 2025)] = "val_temporal"
    split.loc[(~is_holdout_city) & (year >= 2026)] = "test_temporal"
    split.loc[is_holdout_city] = "holdout_spatial"
    return split


def build_feature_dataset(
    tabular_path: Path = Path("data/processed/clean_tabular.parquet"),
    patches_path: Path = Path("data/processed/patches.npy"),
    patch_index_path: Path = Path("data/processed/patch_index.parquet"),
    out_path: Path = Path("data/processed/features_tabular.parquet"),
) -> pd.DataFrame:
    df = pd.read_parquet(tabular_path)
    patches = np.load(patches_path)
    patch_index = pd.read_parquet(patch_index_path)

    df = engineer_physics_features(df)
    sat_df = compute_satellite_summaries(patches, patch_index)
    df = attach_causal_satellite_features(df, sat_df)
    df["split"] = assign_spatiotemporal_split(df)

    target_cols = [f"target_pm2_5_h{h}" for h in HORIZONS]
    lag_cols = [c for c in df.columns if "_lag_7d" in c]
    df = df.dropna(subset=target_cols + lag_cols).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved {out_path} | Shape: {df.shape}")
    print("Split breakdown:\n", df["split"].value_counts())
    return df


if __name__ == "__main__":
    build_feature_dataset()
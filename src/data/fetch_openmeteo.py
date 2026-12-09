import asyncio
from pathlib import Path
import duckdb
import httpx
import numpy as np
import pandas as pd
import yaml

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "precipitation",
    "boundary_layer_height",
]

AQ_VARS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
]


def circular_mean_deg(series: pd.Series) -> float:
    radians = np.deg2rad(series.dropna().to_numpy())
    if len(radians) == 0:
        return np.nan
    sin_mean = np.mean(np.sin(radians))
    cos_mean = np.mean(np.cos(radians))
    return float((np.rad2deg(np.arctan2(sin_mean, cos_mean)) + 360.0) % 360.0)


async def fetch_json(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    params: dict,
    retries: int = 4,
) -> dict:
    async with sem:
        for attempt in range(retries):
            try:
                resp = await client.get(url, params=params, timeout=60.0)
                resp.raise_for_status()
                await asyncio.sleep(0.4)
                return resp.json()
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                if attempt == retries - 1:
                    raise RuntimeError(f"Failed fetching {url}: {exc}") from exc
                await asyncio.sleep(2 ** (attempt + 1))
    return {}


def hourly_to_daily_weather(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"])
    df["date"] = pd.to_datetime(df["time"]).dt.date
    daily = df.groupby("date", as_index=False).agg(
        temp_mean=("temperature_2m", "mean"),
        humidity_mean=("relative_humidity_2m", "mean"),
        wind_speed_mean=("wind_speed_10m", "mean"),
        wind_dir_mean=("wind_direction_10m", circular_mean_deg),
        pressure_mean=("surface_pressure", "mean"),
        precip_sum=("precipitation", "sum"),
        blh_mean=("boundary_layer_height", "mean"),
    )
    return daily


def hourly_to_daily_aq(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"])
    df["date"] = pd.to_datetime(df["time"]).dt.date
    daily = df.groupby("date", as_index=False).agg(
        pm2_5_mean=("pm2_5", "mean"),
        pm2_5_max=("pm2_5", "max"),
        pm10_mean=("pm10", "mean"),
        no2_mean=("nitrogen_dioxide", "mean"),
        so2_mean=("sulphur_dioxide", "mean"),
        co_mean=("carbon_monoxide", "mean"),
        o3_mean=("ozone", "mean"),
    )
    return daily


async def process_city(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    city: str,
    meta: dict,
    start_date: str,
    end_date: str,
    raw_dir: Path,
) -> None:
    out_path = raw_dir / f"{city}.parquet"
    if out_path.exists():
        print(f"[SKIP] {city} already exists at {out_path}")
        return

    base_params = {
        "latitude": meta["lat"],
        "longitude": meta["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }
    w_params = {**base_params, "hourly": ",".join(WEATHER_VARS)}
    aq_params = {**base_params, "hourly": ",".join(AQ_VARS)}

    w_json, aq_json = await asyncio.gather(
        fetch_json(client, sem, WEATHER_URL, w_params),
        fetch_json(client, sem, AQ_URL, aq_params),
    )

    df_w = hourly_to_daily_weather(w_json)
    df_aq = hourly_to_daily_aq(aq_json)
    merged = pd.merge(df_w, df_aq, on="date", how="inner")

    merged.insert(0, "city", city)
    merged["region"] = meta["region"]
    merged["lat"] = float(meta["lat"])
    merged["lon"] = float(meta["lon"])
    merged["holdout"] = bool(meta["holdout"])

    merged.to_parquet(out_path, index=False)
    print(f"[OK]   {city}: saved {len(merged)} daily rows -> {out_path}")


def consolidate_duckdb(raw_dir: Path, processed_dir: Path) -> None:
    db_path = processed_dir / "air_quality.duckdb"
    parquet_out = processed_dir / "clean_tabular.parquet"
    con = duckdb.connect(str(db_path))
    con.execute(f"""
        CREATE OR REPLACE TABLE daily_observations AS
        SELECT *
        FROM read_parquet('{raw_dir.as_posix()}/*.parquet')
        WHERE pm2_5_mean IS NOT NULL
          AND temp_mean IS NOT NULL
          AND humidity_mean IS NOT NULL
          AND wind_speed_mean IS NOT NULL
          AND blh_mean IS NOT NULL
        ORDER BY city, date;
    """)
    con.execute(
        f"COPY daily_observations TO '{parquet_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )
    summary = con.execute("""
        SELECT city, region, holdout, COUNT(*) AS rows, MIN(date) AS min_date, MAX(date) AS max_date
        FROM daily_observations
        GROUP BY city, region, holdout
        ORDER BY region, city;
    """).fetchdf()
    print("\n--- Consolidated Dataset Summary ---")
    print(summary.to_string(index=False))
    con.close()


async def main() -> None:
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(2)
    async with httpx.AsyncClient() as client:
        tasks = [
            process_city(
                client=client,
                sem=sem,
                city=city,
                meta=meta,
                start_date=cfg["date_range"]["start_date"],
                end_date=cfg["date_range"]["end_date"],
                raw_dir=raw_dir,
            )
            for city, meta in cfg["cities"].items()
        ]
        await asyncio.gather(*tasks)

    consolidate_duckdb(raw_dir, processed_dir)


if __name__ == "__main__":
    asyncio.run(main())
"""Source 1: Fetch hourly historical weather & rainfall from Open-Meteo Archive API.

Fetches hourly weather observations for 25–31 Aug 2026 (Asia/Bangkok) mapped to
the 100 Bangkok CCTV camera coordinates in ``data/raw/cameras.csv``.

Outputs:
  - ``data/external/open_meteo_raw.json``: Raw API response cache (reproducible with ``--use-cache``).
  - ``data/external/open_meteo_hourly.csv`` (UTF-8-SIG, 16,800 rows):
      camera_id, date, hour, timestamp, rain_mm, rain_raw_mm, precipitation_mm,
      weather_code, temperature_c, relative_humidity_pct, wind_speed_kmh,
      cloud_cover_pct, grid_lat, grid_lon
  - ``data/processed/weather.csv`` (UTF-8-SIG, Tech 3 ``app.py`` compatible):
      camera_id, date, hour, timestamp, rain_mm, precipitation_mm, weather_code,
      cloud_cover_pct

Usage:
    python -m src.scraping.fetch_open_meteo
    python -m src.scraping.fetch_open_meteo --batch-size 20 --delay 1.0
    python -m src.scraping.fetch_open_meteo --use-cache
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import (
    BKK_LAT_BOUNDS,
    BKK_LON_BOUNDS,
    CSV_ENCODING,
    END_DATE,
    EXPORT_WEATHER_CSV,
    EXT_OPEN_METEO_CSV,
    EXT_OPEN_METEO_RAW_JSON,
    RAIN_SENSITIVITY_THRESHOLDS_MM,
    RAIN_THRESHOLD_MM,
    RAW_CAMERAS_CSV,
    RAW_CAMERA_HOUR_CSV,
    START_DATE,
    TIMEZONE,
    ensure_directories,
    setup_logging,
)

LOGGER = setup_logging(__name__)

OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARIABLES: tuple[str, ...] = (
    "precipitation",
    "rain",
    "weather_code",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
)
DASHBOARD_COLUMNS: tuple[str, ...] = (
    "camera_id",
    "date",
    "hour",
    "timestamp",
    "rain_mm",
    "precipitation_mm",
    "weather_code",
    "cloud_cover_pct",
)
USER_AGENT: str = "DSDE-CEDT-Bangkok-CCTV-Project/1.0 (academic-research)"


def load_camera_coordinates(cameras_path: Path) -> pd.DataFrame:
    """Load and validate camera_id, latitude, and longitude from cameras.csv."""
    if not cameras_path.exists():
        raise FileNotFoundError(f"Camera metadata file not found: {cameras_path}")

    df = pd.read_csv(cameras_path)
    required = {"camera_id", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {cameras_path}: {sorted(missing)}")

    cams = df[["camera_id", "latitude", "longitude"]].copy()
    if cams.isna().any().any():
        raise ValueError(f"Null values found in camera coordinates: {cams.isna().sum().to_dict()}")
    if cams["camera_id"].duplicated().any():
        raise ValueError("Duplicate camera_id values found in cameras.csv")

    lat_ok = cams["latitude"].between(BKK_LAT_BOUNDS[0], BKK_LAT_BOUNDS[1]).all()
    lon_ok = cams["longitude"].between(BKK_LON_BOUNDS[0], BKK_LON_BOUNDS[1]).all()
    if not (lat_ok and lon_ok):
        raise ValueError(
            f"Camera coordinates fall outside Bangkok bounds {BKK_LAT_BOUNDS} / {BKK_LON_BOUNDS}"
        )

    cams["camera_id"] = cams["camera_id"].astype(int)
    cams = cams.sort_values("camera_id").reset_index(drop=True)
    LOGGER.info(
        "Loaded %d cameras | lat=[%.5f, %.5f] | lon=[%.5f, %.5f]",
        len(cams),
        cams["latitude"].min(),
        cams["latitude"].max(),
        cams["longitude"].min(),
        cams["longitude"].max(),
    )
    return cams


def build_query_batches(
    cameras_df: pd.DataFrame,
    batch_size: int = 20,
) -> list[pd.DataFrame]:
    """Split cameras into sequential batches of ``batch_size`` preserving exact coordinates."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    batches = [
        cameras_df.iloc[start : start + batch_size].reset_index(drop=True)
        for start in range(0, len(cameras_df), batch_size)
    ]
    LOGGER.info("Split %d cameras into %d batch(es) (batch_size=%d)", len(cameras_df), len(batches), batch_size)
    return batches


def fetch_batch_from_api(
    session: requests.Session,
    batch_df: pd.DataFrame,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    tz: str = TIMEZONE,
    timeout: int = 30,
    max_retries: int = 4,
) -> list[dict[str, Any]]:
    """Query Open-Meteo Archive API for a coordinate batch with retry/backoff."""
    params = {
        "latitude": ",".join(f"{lat:.5f}" for lat in batch_df["latitude"]),
        "longitude": ",".join(f"{lon:.5f}" for lon in batch_df["longitude"]),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": tz,
        "hourly": ",".join(HOURLY_VARIABLES),
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
            if resp.status_code == 200:
                payload = resp.json()
                results = [payload] if isinstance(payload, dict) else payload
                if not isinstance(results, list) or len(results) != len(batch_df):
                    raise ValueError(
                        f"Expected {len(batch_df)} location objects, got {type(results).__name__} "
                        f"of length {len(results) if isinstance(results, list) else 'N/A'}"
                    )
                wrapped: list[dict[str, Any]] = []
                for row, item in zip(batch_df.itertuples(index=False), results):
                    wrapped.append(
                        {
                            "camera_id": int(row.camera_id),
                            "request_lat": float(row.latitude),
                            "request_lon": float(row.longitude),
                            "response": item,
                        }
                    )
                return wrapped

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else float(2**attempt)
                LOGGER.warning(
                    "Open-Meteo HTTP %d (attempt %d/%d); retrying in %.1fs...",
                    resp.status_code,
                    attempt + 1,
                    max_retries,
                    wait_s,
                )
                time.sleep(wait_s)
                continue

            raise RuntimeError(
                f"Open-Meteo API error HTTP {resp.status_code}: {resp.text[:500]}"
            )
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                wait_s = float(2**attempt)
                LOGGER.warning(
                    "Request exception (%s) on attempt %d/%d; retrying in %.1fs...",
                    exc,
                    attempt + 1,
                    max_retries,
                    wait_s,
                )
                time.sleep(wait_s)
            else:
                raise RuntimeError(f"Open-Meteo request failed after {max_retries + 1} attempts") from last_exc

    raise RuntimeError("Unexpected retry loop exit") from last_exc


def fetch_all_batches(
    batches: list[pd.DataFrame],
    start_date: str,
    end_date: str,
    tz: str,
    delay: float,
) -> list[dict[str, Any]]:
    """Fetch all coordinate batches sequentially with polite delay."""
    all_records: list[dict[str, Any]] = []
    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})
        for idx, batch_df in enumerate(batches, start=1):
            LOGGER.info(
                "Fetching batch %d/%d (%d cameras: id %d..%d)...",
                idx,
                len(batches),
                len(batch_df),
                int(batch_df["camera_id"].min()),
                int(batch_df["camera_id"].max()),
            )
            batch_records = fetch_batch_from_api(
                session=session,
                batch_df=batch_df,
                start_date=start_date,
                end_date=end_date,
                tz=tz,
            )
            all_records.extend(batch_records)
            if idx < len(batches) and delay > 0:
                time.sleep(delay)
    return all_records


def parse_hourly_response(cached_records: list[dict[str, Any]]) -> pd.DataFrame:
    """Parse cached Open-Meteo records into a tidy camera × date × hour DataFrame."""
    frames: list[pd.DataFrame] = []
    for rec in cached_records:
        cam_id = int(rec["camera_id"])
        resp = rec["response"]
        hourly = resp.get("hourly")
        if not hourly or "time" not in hourly:
            raise ValueError(f"Missing 'hourly.time' in response for camera_id={cam_id}")

        ts = pd.to_datetime(hourly["time"])
        frame = pd.DataFrame(
            {
                "camera_id": cam_id,
                "date": ts.strftime("%Y-%m-%d"),
                "hour": ts.hour.astype(int),
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "rain_raw_mm": pd.to_numeric(hourly.get("rain"), errors="coerce"),
                "precipitation_mm": pd.to_numeric(hourly.get("precipitation"), errors="coerce"),
                "weather_code": pd.Series(hourly.get("weather_code"), dtype="Int64"),
                "temperature_c": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
                "relative_humidity_pct": pd.to_numeric(hourly.get("relative_humidity_2m"), errors="coerce"),
                "wind_speed_kmh": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
                "cloud_cover_pct": pd.to_numeric(hourly.get("cloud_cover"), errors="coerce"),
                "grid_lat": float(resp["latitude"]),
                "grid_lon": float(resp["longitude"]),
            }
        )
        frames.append(frame)

    weather_df = pd.concat(frames, ignore_index=True)

    # Compare raw 'rain' vs 'precipitation' and choose the more complete column for rain_mm
    diff_mask = (weather_df["precipitation_mm"] - weather_df["rain_raw_mm"]).abs() > 1e-6
    n_diff = int(diff_mask.sum())
    precip_only = int(((weather_df["precipitation_mm"] > 0) & (weather_df["rain_raw_mm"] == 0)).sum())
    rain_only = int(((weather_df["rain_raw_mm"] > 0) & (weather_df["precipitation_mm"] == 0)).sum())
    max_abs_diff = float((weather_df["precipitation_mm"] - weather_df["rain_raw_mm"]).abs().max())
    sum_rain = float(weather_df["rain_raw_mm"].sum())
    sum_precip = float(weather_df["precipitation_mm"].sum())

    LOGGER.info(
        "Comparison [rain vs precipitation]: differing_rows=%d | precip>0 & rain==0: %d | "
        "rain>0 & precip==0: %d | max_abs_diff=%.4f mm | sum(rain)=%.2f mm | sum(precip)=%.2f mm",
        n_diff,
        precip_only,
        rain_only,
        max_abs_diff,
        sum_rain,
        sum_precip,
    )

    if precip_only > 0 or sum_precip > sum_rain + 1e-6:
        weather_df["rain_mm"] = weather_df["precipitation_mm"]
        LOGGER.info(
            "Selected 'precipitation' as canonical 'rain_mm' (captures %d additional positive-rain rows).",
            precip_only,
        )
    else:
        weather_df["rain_mm"] = weather_df["rain_raw_mm"]
        if n_diff == 0:
            LOGGER.info("Columns 'rain' and 'precipitation' are identical across all rows; using 'rain' as 'rain_mm'.")
        else:
            LOGGER.info("Selected 'rain' as canonical 'rain_mm' (both raw columns retained).")

    col_order = [
        "camera_id",
        "date",
        "hour",
        "timestamp",
        "rain_mm",
        "rain_raw_mm",
        "precipitation_mm",
        "weather_code",
        "temperature_c",
        "relative_humidity_pct",
        "wind_speed_kmh",
        "cloud_cover_pct",
        "grid_lat",
        "grid_lon",
    ]
    weather_df = weather_df[col_order].sort_values(["camera_id", "date", "hour"]).reset_index(drop=True)
    return weather_df


def validate_weather_df(
    weather_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    expected_cameras: int = 100,
) -> None:
    """Validate row count, key uniqueness, missing values, non-negative rain, and grid cells."""
    n_days = (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days + 1
    expected_rows = expected_cameras * n_days * 24

    if len(weather_df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows ({expected_cameras} cams × {n_days} days × 24h), got {len(weather_df)}")

    dups = int(weather_df.duplicated(subset=["camera_id", "date", "hour"]).sum())
    if dups != 0:
        raise ValueError(f"Found {dups} duplicate (camera_id, date, hour) rows")

    critical_cols = ["camera_id", "date", "hour", "timestamp", "rain_mm", "rain_raw_mm", "precipitation_mm", "grid_lat", "grid_lon"]
    null_counts = weather_df[critical_cols].isna().sum()
    if (null_counts > 0).any():
        raise ValueError(f"Missing values found in critical columns: {null_counts[null_counts > 0].to_dict()}")

    if (weather_df["rain_mm"] < 0).any() or (weather_df["precipitation_mm"] < 0).any():
        raise ValueError("Negative rainfall/precipitation values detected")

    all_nulls = weather_df.isna().sum().to_dict()
    grid_counts = (
        weather_df[["camera_id", "grid_lat", "grid_lon"]]
        .drop_duplicates()
        .groupby(["grid_lat", "grid_lon"])
        .size()
    )

    LOGGER.info(
        "Validation PASSED | rows=%d | duplicates=0 | nulls_in_rain_mm=0 | nulls_in_precipitation_mm=0",
        len(weather_df),
    )
    LOGGER.info("Null counts across all columns: %s", all_nulls)
    LOGGER.info(
        "Spatial grid snapping: %d cameras map to %d unique (grid_lat, grid_lon) cell(s) "
        "| cameras/cell: min=%d, median=%.1f, max=%d",
        weather_df["camera_id"].nunique(),
        len(grid_counts),
        int(grid_counts.min()),
        float(grid_counts.median()),
        int(grid_counts.max()),
    )
    for (glat, glon), cnt in grid_counts.sort_values(ascending=False).items():
        LOGGER.info("  Grid cell (%.5f, %.5f): %d camera(s)", glat, glon, int(cnt))


def save_outputs(
    weather_df: pd.DataFrame,
    cached_records: list[dict[str, Any]],
    csv_path: Path,
    dashboard_csv_path: Path,
    raw_json_path: Path,
    start_date: str,
    end_date: str,
    write_raw_cache: bool = True,
) -> None:
    """Save raw JSON cache, full hourly CSV, and Tech 3 dashboard weather.csv (UTF-8-SIG)."""
    if write_raw_cache:
        cache_obj = {
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "url": OPEN_METEO_ARCHIVE_URL,
            "start_date": start_date,
            "end_date": end_date,
            "timezone": TIMEZONE,
            "hourly_variables": list(HOURLY_VARIABLES),
            "n_cameras": len(cached_records),
            "records": cached_records,
        }
        raw_json_path.parent.mkdir(parents=True, exist_ok=True)
        raw_json_path.write_text(json.dumps(cache_obj, ensure_ascii=False), encoding="utf-8")
        LOGGER.info("Saved raw API cache -> %s (%.1f KB)", raw_json_path, raw_json_path.stat().st_size / 1024)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_csv(csv_path, index=False, encoding=CSV_ENCODING)
    LOGGER.info("Saved full hourly weather CSV -> %s (%d rows)", csv_path, len(weather_df))

    dashboard_csv_path.parent.mkdir(parents=True, exist_ok=True)
    weather_df[list(DASHBOARD_COLUMNS)].to_csv(dashboard_csv_path, index=False, encoding=CSV_ENCODING)
    LOGGER.info("Saved Tech 3 dashboard CSV -> %s (%d rows)", dashboard_csv_path, len(weather_df))


def _count_paired_camera_hours(df: pd.DataFrame, threshold: float) -> int:
    """Count (camera_id, hour) pairs having both >=1 rain and >=1 dry observation."""
    if df.empty:
        return 0
    is_rain = df["rain_mm"] >= threshold
    grouped = is_rain.groupby([df["camera_id"], df["hour"]]).agg(has_rain="any", has_dry=lambda s: (~s).any())
    return int((grouped["has_rain"] & grouped["has_dry"]).sum())


def report_quality_and_sample_sizes(
    weather_df: pd.DataFrame,
    camera_hour_path: Path,
) -> None:
    """Join with camera_hour.csv and log match rate + usable rain sample sizes."""
    if not camera_hour_path.exists():
        LOGGER.warning("camera_hour.csv not found at %s; skipping join report.", camera_hour_path)
        return

    ch = pd.read_csv(camera_hour_path)
    merged = ch.merge(
        weather_df[["camera_id", "date", "hour", "rain_mm", "precipitation_mm"]],
        on=["camera_id", "date", "hour"],
        how="left",
        indicator=True,
    )
    matched = int((merged["_merge"] == "both").sum())
    total_ch = len(merged)
    match_pct = (matched / total_ch * 100.0) if total_ch else 0.0
    LOGGER.info(
        "Join check vs camera_hour.csv on (camera_id, date, hour): %d / %d matched (%.2f%%) | rain_mm nulls=%d",
        matched,
        total_ch,
        match_pct,
        int(merged["rain_mm"].isna().sum()),
    )

    usable = merged[(merged["low_coverage"] == 0) & (merged["total_index"].notna())].copy()
    LOGGER.info(
        "Usable analysis rows (low_coverage == 0 & total_index.notna()): %d / %d (%.2f%%)",
        len(usable),
        total_ch,
        len(usable) / total_ch * 100.0,
    )

    # Daily rainfall summary on usable rows
    daily_rows = []
    for date_val, grp in usable.groupby("date"):
        day_grp = grp[grp["light"] == "day"]
        daily_rows.append(
            {
                "date": date_val,
                "day_name": grp["day_name"].iloc[0],
                "usable_rows": len(grp),
                "rain_rows_>=0.5": int((grp["rain_mm"] >= RAIN_THRESHOLD_MM).sum()),
                "day_rain_>=0.5": int((day_grp["rain_mm"] >= RAIN_THRESHOLD_MM).sum()),
                "rainy_cams_>=0.5": int(grp.loc[grp["rain_mm"] >= RAIN_THRESHOLD_MM, "camera_id"].nunique()),
                "max_rain_mm": round(float(grp["rain_mm"].max()), 2),
            }
        )
    daily_df = pd.DataFrame(daily_rows)
    LOGGER.info("\n=== Daily Rainfall Overview (Usable Rows) ===\n%s", daily_df.to_string(index=False))

    # Threshold breakdown: Overall + by light regime
    light_rows = []
    for thr in RAIN_SENSITIVITY_THRESHOLDS_MM:
        for label, sub in [
            ("ALL_USABLE", usable),
            ("day (07-17)", usable[usable["light"] == "day"]),
            ("twilight (06,18)", usable[usable["light"] == "twilight"]),
            ("night (19-21)", usable[usable["light"] == "night"]),
        ]:
            rain_sub = sub[sub["rain_mm"] >= thr]
            n_total = len(sub)
            n_rain = len(rain_sub)
            light_rows.append(
                {
                    "threshold_mm": thr,
                    "segment": label,
                    "usable_rows": n_total,
                    "rain_rows": n_rain,
                    "rain_pct": round((n_rain / n_total * 100.0) if n_total else 0.0, 2),
                    "rainy_cameras": int(rain_sub["camera_id"].nunique()),
                    "paired_cam_hrs": _count_paired_camera_hours(sub, thr),
                }
            )
    light_summary_df = pd.DataFrame(light_rows)
    LOGGER.info(
        "\n=== Rain Sample Sizes on Usable Rows by Light Regime ===\n%s",
        light_summary_df.to_string(index=False),
    )

    # Weekday vs Weekend within daytime (primary analysis)
    day_usable = usable[usable["light"] == "day"]
    wk_rows = []
    for thr in RAIN_SENSITIVITY_THRESHOLDS_MM:
        for wk_flag, wk_label in [(0, "weekday (Mon-Fri)"), (1, "weekend (Sat-Sun)")]:
            sub = day_usable[day_usable["is_weekend"] == wk_flag]
            rain_sub = sub[sub["rain_mm"] >= thr]
            n_total = len(sub)
            n_rain = len(rain_sub)
            wk_rows.append(
                {
                    "threshold_mm": thr,
                    "daytime_segment": wk_label,
                    "usable_rows": n_total,
                    "rain_rows": n_rain,
                    "rain_pct": round((n_rain / n_total * 100.0) if n_total else 0.0, 2),
                    "rainy_cameras": int(rain_sub["camera_id"].nunique()),
                    "paired_cam_hrs": _count_paired_camera_hours(sub, thr),
                }
            )
    wk_summary_df = pd.DataFrame(wk_rows)
    LOGGER.info(
        "\n=== Daytime (light == 'day') Rain Sample Sizes: Weekday vs Weekend ===\n%s",
        wk_summary_df.to_string(index=False),
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Fetch hourly historical weather from Open-Meteo Archive API for 100 Bangkok CCTV cameras."
    )
    parser.add_argument(
        "--cameras",
        type=Path,
        default=RAW_CAMERAS_CSV,
        help=f"Path to cameras.csv (default: {RAW_CAMERAS_CSV})",
    )
    parser.add_argument(
        "--camera-hour",
        type=Path,
        default=RAW_CAMERA_HOUR_CSV,
        help=f"Path to camera_hour.csv for join & sample-size report (default: {RAW_CAMERA_HOUR_CSV})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXT_OPEN_METEO_CSV,
        help=f"Output full hourly CSV path (default: {EXT_OPEN_METEO_CSV})",
    )
    parser.add_argument(
        "--dashboard-output",
        type=Path,
        default=EXPORT_WEATHER_CSV,
        help=f"Output Tech 3 dashboard weather.csv path (default: {EXPORT_WEATHER_CSV})",
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=EXT_OPEN_METEO_RAW_JSON,
        help=f"Path to cache raw API JSON (default: {EXT_OPEN_METEO_RAW_JSON})",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=START_DATE,
        help=f"Start date YYYY-MM-DD (default: {START_DATE})",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=END_DATE,
        help=f"End date YYYY-MM-DD (default: {END_DATE})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Coordinates per API batch request (default: 20)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to sleep between API batch calls (default: 1.0)",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Re-parse from existing raw JSON cache instead of calling the live API",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    ensure_directories()
    LOGGER.info(
        "Starting Open-Meteo fetch | cameras=%s | dates=%s..%s | tz=%s | use_cache=%s",
        args.cameras,
        args.start_date,
        args.end_date,
        TIMEZONE,
        args.use_cache,
    )

    cameras_df = load_camera_coordinates(args.cameras)

    if args.use_cache:
        if not args.raw_cache.exists():
            raise FileNotFoundError(f"Cache file not found: {args.raw_cache}")
        cache_obj = json.loads(args.raw_cache.read_text(encoding="utf-8"))
        cached_records = cache_obj["records"]
        LOGGER.info("Loaded %d cached camera records from %s", len(cached_records), args.raw_cache)
    else:
        batches = build_query_batches(cameras_df, batch_size=args.batch_size)
        cached_records = fetch_all_batches(
            batches=batches,
            start_date=args.start_date,
            end_date=args.end_date,
            tz=TIMEZONE,
            delay=args.delay,
        )

    weather_df = parse_hourly_response(cached_records)
    validate_weather_df(
        weather_df=weather_df,
        start_date=args.start_date,
        end_date=args.end_date,
        expected_cameras=len(cameras_df),
    )
    save_outputs(
        weather_df=weather_df,
        cached_records=cached_records,
        csv_path=args.output,
        dashboard_csv_path=args.dashboard_output,
        raw_json_path=args.raw_cache,
        start_date=args.start_date,
        end_date=args.end_date,
        write_raw_cache=not args.use_cache,
    )
    report_quality_and_sample_sizes(
        weather_df=weather_df,
        camera_hour_path=args.camera_hour,
    )
    LOGGER.info("Open-Meteo pipeline completed successfully.")


if __name__ == "__main__":
    main()

"""Merge Tech 1 CCTV hourly detections with weather and combined camera context.

Inputs:
  - ``data/raw/camera_hour.csv`` (10,728 rows: camera × date × hour detections)
  - ``data/processed/weather.csv`` (16,800 rows: Open-Meteo hourly weather)
  - ``data/processed/camera_context.csv`` (100 rows: cameras + OSM POI + Traffy Fondue)
  - Optional hooks:
      - ``data/raw/camera_clusters.csv`` (from Tech 3; left-joined on ``camera_id``)
      - ``data/raw/yolo_accuracy.csv`` (from Tech 1 ``evaluate_labels.py``; logged)

Output:
  - ``data/processed/merged_hourly.csv`` (10,728 rows, UTF-8-SIG, no ``ip_address``)

Usage:
    python -m src.analysis.merge_datasets
    python -m src.analysis.merge_datasets --rain-threshold 0.5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CSV_ENCODING,
    DROP_PII_COLUMNS,
    EXPORT_CAMERA_CONTEXT_CSV,
    EXPORT_WEATHER_CSV,
    HEAVY_RAIN_THRESHOLD_MM,
    JOIN_KEYS_CAMERA,
    JOIN_KEYS_HOURLY,
    MERGED_ANALYSIS_CSV,
    OPTIONAL_CLUSTERS_CSV,
    OPTIONAL_YOLO_ACCURACY_CSV,
    RAIN_THRESHOLD_MM,
    RAW_CAMERA_HOUR_CSV,
    ensure_directories,
    setup_logging,
)

LOGGER = setup_logging(__name__)


def _drop_pii(df: pd.DataFrame) -> pd.DataFrame:
    """Defensively drop any PII columns (e.g. ip_address) if present."""
    to_drop = [c for c in DROP_PII_COLUMNS if c in df.columns]
    if to_drop:
        LOGGER.warning("Dropping PII column(s): %s", to_drop)
        return df.drop(columns=to_drop)
    return df


def _classify_time_block(hour: pd.Series) -> pd.Series:
    """Map hour (6..21) to interpretable Bangkok time-of-day blocks."""
    conditions = [
        hour.between(7, 9),
        hour.between(10, 15),
        hour.between(16, 17),
        hour.isin([6, 18]),
        hour.between(19, 21),
    ]
    choices = [
        "Morning Peak (07-09)",
        "Midday (10-15)",
        "Evening Commute (16-17)",
        "Twilight (06, 18)",
        "Night (19-21)",
    ]
    return pd.Series(np.select(conditions, choices, default="Other"), index=hour.index)


def _classify_rain_intensity(
    rain_mm: pd.Series,
    rain_threshold: float = RAIN_THRESHOLD_MM,
    heavy_threshold: float = HEAVY_RAIN_THRESHOLD_MM,
) -> pd.Series:
    """Bin hourly rainfall into dry / trace / light / moderate_heavy categories."""
    conditions = [
        rain_mm < 0.1,
        (rain_mm >= 0.1) & (rain_mm < rain_threshold),
        (rain_mm >= rain_threshold) & (rain_mm < heavy_threshold),
        rain_mm >= heavy_threshold,
    ]
    choices = [
        "dry (<0.1)",
        f"trace (0.1-<{rain_threshold:g})",
        f"light ({rain_threshold:g}-<{heavy_threshold:g})",
        f"moderate_heavy (>={heavy_threshold:g})",
    ]
    return pd.Series(np.select(conditions, choices, default="unknown"), index=rain_mm.index)


def load_and_prepare_weather(weather_path: Path) -> pd.DataFrame:
    """Load weather.csv, validate uniqueness, and compute 1-hour lagged rainfall."""
    if not weather_path.exists():
        raise FileNotFoundError(f"Weather file not found: {weather_path}")

    w = _drop_pii(pd.read_csv(weather_path))
    w["camera_id"] = w["camera_id"].astype(int)
    w["hour"] = w["hour"].astype(int)

    dups = int(w.duplicated(subset=list(JOIN_KEYS_HOURLY)).sum())
    if dups != 0:
        raise ValueError(f"Duplicate {JOIN_KEYS_HOURLY} rows in {weather_path}: {dups}")

    w = w.sort_values(["camera_id", "date", "hour"]).reset_index(drop=True)
    # Compute true 1-hour lagged rainfall across the continuous 24h series before joining
    w["rain_prev_1h_mm"] = w.groupby("camera_id")["rain_mm"].shift(1)
    return w


def load_and_prepare_context(context_path: Path) -> pd.DataFrame:
    """Load camera_context.csv and validate unique camera_id."""
    if not context_path.exists():
        raise FileNotFoundError(f"Camera context file not found: {context_path}")

    ctx = _drop_pii(pd.read_csv(context_path))
    ctx["camera_id"] = ctx["camera_id"].astype(int)
    if ctx["camera_id"].duplicated().any():
        raise ValueError(f"Duplicate camera_id rows in {context_path}")
    return ctx


def merge_optional_hooks(
    merged_df: pd.DataFrame,
    clusters_path: Path = OPTIONAL_CLUSTERS_CSV,
    yolo_accuracy_path: Path = OPTIONAL_YOLO_ACCURACY_CSV,
) -> pd.DataFrame:
    """Optionally left-join Tech 3 camera_clusters.csv and log Tech 1 yolo_accuracy.csv."""
    if clusters_path.exists():
        cl = _drop_pii(pd.read_csv(clusters_path))
        if "camera_id" not in cl.columns:
            LOGGER.warning("Optional %s found but missing 'camera_id'; skipping.", clusters_path)
        else:
            cl["camera_id"] = cl["camera_id"].astype(int)
            new_cols = ["camera_id"] + [c for c in cl.columns if c != "camera_id" and c not in merged_df.columns]
            if len(new_cols) > 1:
                merged_df = merged_df.merge(
                    cl[new_cols].drop_duplicates(subset=["camera_id"]),
                    on=list(JOIN_KEYS_CAMERA),
                    how="left",
                    validate="many_to_one",
                )
                LOGGER.info(
                    "Merged optional Tech 3 clusters from %s | added_cols=%s | matched_cameras=%d",
                    clusters_path,
                    new_cols[1:],
                    int(merged_df.loc[merged_df[new_cols[1]].notna(), "camera_id"].nunique()),
                )
    else:
        LOGGER.info("Optional hook: %s not present yet (will merge automatically when Tech 3 delivers it).", clusters_path)

    if yolo_accuracy_path.exists():
        ya = pd.read_csv(yolo_accuracy_path)
        LOGGER.info("Loaded optional Tech 1 YOLO accuracy table from %s (%d rows):\n%s", yolo_accuracy_path, len(ya), ya.to_string(index=False))
    else:
        LOGGER.info("Optional hook: %s not present yet (Tech 1 evaluate_labels pending).", yolo_accuracy_path)

    return merged_df


def build_merged_hourly(
    camera_hour_path: Path,
    weather_path: Path,
    context_path: Path,
    clusters_path: Path,
    yolo_accuracy_path: Path,
    rain_threshold: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Merge camera_hour + weather + camera_context and derive analysis flags."""
    if not camera_hour_path.exists():
        raise FileNotFoundError(f"camera_hour.csv not found: {camera_hour_path}")

    ch = _drop_pii(pd.read_csv(camera_hour_path))
    ch["camera_id"] = ch["camera_id"].astype(int)
    ch["hour"] = ch["hour"].astype(int)

    dups = int(ch.duplicated(subset=list(JOIN_KEYS_HOURLY)).sum())
    if dups != 0:
        raise ValueError(f"Duplicate {JOIN_KEYS_HOURLY} rows in camera_hour.csv: {dups}")

    weather = load_and_prepare_weather(weather_path)
    context = load_and_prepare_context(context_path)

    # Sanity-check coordinate consistency before dropping duplicate metadata cols from camera_hour
    coord_chk = ch[["camera_id", "latitude", "longitude"]].drop_duplicates().merge(
        context[["camera_id", "latitude", "longitude"]],
        on="camera_id",
        suffixes=("_ch", "_ctx"),
    )
    max_lat_diff = float((coord_chk["latitude_ch"] - coord_chk["latitude_ctx"]).abs().max())
    max_lon_diff = float((coord_chk["longitude_ch"] - coord_chk["longitude_ctx"]).abs().max())
    if max_lat_diff > 1e-5 or max_lon_diff > 1e-5:
        raise ValueError(f"Coordinate mismatch between camera_hour and camera_context: lat={max_lat_diff}, lon={max_lon_diff}")

    overlap_cols = [c for c in ("name_en", "latitude", "longitude") if c in ch.columns]
    ch_clean = ch.drop(columns=overlap_cols)

    # 1. Join weather on (camera_id, date, hour)
    merged = ch_clean.merge(
        weather,
        on=list(JOIN_KEYS_HOURLY),
        how="left",
        validate="one_to_one",
    )
    weather_matched = int(merged["rain_mm"].notna().sum())

    # 2. Join camera_context on (camera_id)
    merged = merged.merge(
        context,
        on=list(JOIN_KEYS_CAMERA),
        how="left",
        validate="many_to_one",
    )
    context_matched = int(merged["road_class"].notna().sum())

    # 3. Derive analysis flags
    merged["is_usable"] = ((merged["low_coverage"] == 0) & (merged["total_index"].notna())).astype(int)
    merged["is_rain"] = (merged["rain_mm"] >= rain_threshold).astype(int)
    merged["rain_intensity_bin"] = _classify_rain_intensity(merged["rain_mm"], rain_threshold=rain_threshold)
    merged["time_block"] = _classify_time_block(merged["hour"])

    # 4. Optional hooks
    merged = merge_optional_hooks(merged, clusters_path=clusters_path, yolo_accuracy_path=yolo_accuracy_path)

    # Final validation & summary logging
    assert len(merged) == len(ch), f"Row count changed during merge: {len(ch)} -> {len(merged)}"
    assert "ip_address" not in merged.columns, "ip_address must not exist in merged output"

    weather_nulls = int(merged[["rain_mm", "precipitation_mm", "weather_code", "cloud_cover_pct"]].isna().sum().sum())
    context_nulls = int(merged[["road_class", "flood_risk_tier", "near_rail_500m", "has_school_300m", "has_mall_300m"]].isna().sum().sum())
    usable_rows = int(merged["is_usable"].sum())
    usable_day = int(((merged["is_usable"] == 1) & (merged["light"] == "day")).sum())
    usable_day_rain = int(((merged["is_usable"] == 1) & (merged["light"] == "day") & (merged["is_rain"] == 1)).sum())

    LOGGER.info(
        "Merge verification PASSED | total_rows=%d | cols=%d | weather_match=%d/%d (%.2f%%) | context_match=%d/%d (%.2f%%)",
        len(merged),
        merged.shape[1],
        weather_matched,
        len(merged),
        weather_matched / len(merged) * 100.0,
        context_matched,
        len(merged),
        context_matched / len(merged) * 100.0,
    )
    LOGGER.info(
        "Null checks | weather_nulls=%d | context_nulls=%d | ip_address_present=%s",
        weather_nulls,
        context_nulls,
        "ip_address" in merged.columns,
    )
    LOGGER.info(
        "Usable rows summary | all_usable=%d | usable_day=%d | usable_day_rain(>=%.2fmm)=%d (%.2f%%)",
        usable_rows,
        usable_day,
        rain_threshold,
        usable_day_rain,
        usable_day_rain / usable_day * 100.0 if usable_day else 0.0,
    )

    if weather_nulls > 0 or context_nulls > 0:
        raise ValueError(f"Unexpected join nulls: weather_nulls={weather_nulls}, context_nulls={context_nulls}")

    return merged


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Merge camera_hour.csv + weather.csv + camera_context.csv into merged_hourly.csv."
    )
    parser.add_argument(
        "--camera-hour",
        type=Path,
        default=RAW_CAMERA_HOUR_CSV,
        help=f"Path to camera_hour.csv (default: {RAW_CAMERA_HOUR_CSV})",
    )
    parser.add_argument(
        "--weather",
        type=Path,
        default=EXPORT_WEATHER_CSV,
        help=f"Path to weather.csv (default: {EXPORT_WEATHER_CSV})",
    )
    parser.add_argument(
        "--context",
        type=Path,
        default=EXPORT_CAMERA_CONTEXT_CSV,
        help=f"Path to camera_context.csv (default: {EXPORT_CAMERA_CONTEXT_CSV})",
    )
    parser.add_argument(
        "--clusters",
        type=Path,
        default=OPTIONAL_CLUSTERS_CSV,
        help=f"Optional Tech 3 camera_clusters.csv (default: {OPTIONAL_CLUSTERS_CSV})",
    )
    parser.add_argument(
        "--yolo-accuracy",
        type=Path,
        default=OPTIONAL_YOLO_ACCURACY_CSV,
        help=f"Optional Tech 1 yolo_accuracy.csv (default: {OPTIONAL_YOLO_ACCURACY_CSV})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=MERGED_ANALYSIS_CSV,
        help=f"Output merged CSV path (default: {MERGED_ANALYSIS_CSV})",
    )
    parser.add_argument(
        "--rain-threshold",
        type=float,
        default=RAIN_THRESHOLD_MM,
        help=f"Primary rain threshold in mm/hr (default: {RAIN_THRESHOLD_MM})",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    ensure_directories()
    LOGGER.info("Starting dataset merge | rain_threshold=%.2f mm/hr", args.rain_threshold)

    merged = build_merged_hourly(
        camera_hour_path=args.camera_hour,
        weather_path=args.weather,
        context_path=args.context,
        clusters_path=args.clusters,
        yolo_accuracy_path=args.yolo_accuracy,
        rain_threshold=args.rain_threshold,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False, encoding=CSV_ENCODING)
    LOGGER.info("Saved analysis-ready master table -> %s (%d × %d)", args.output, len(merged), merged.shape[1])


if __name__ == "__main__":
    main()

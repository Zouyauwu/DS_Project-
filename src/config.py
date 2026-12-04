"""Shared project configuration, paths, schema constants, and logging helpers.

Grounded in Tech 1 processed tables (100 Bangkok BMA CCTV cameras,
25–31 Aug 2026, Asia/Bangkok timezone) and aligned with Tech 3's dashboard.
"""
from __future__ import annotations

import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Directory Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
EXTERNAL_DIR: Path = DATA_DIR / "external"
PROCESSED_DIR: Path = DATA_DIR / "processed"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"

# ---------------------------------------------------------------------------
# Input Files (from Tech 1 & optional future hooks from Tech 1 / Tech 3)
# ---------------------------------------------------------------------------
RAW_CAMERAS_CSV: Path = RAW_DIR / "cameras.csv"
RAW_CAMERA_HOUR_CSV: Path = RAW_DIR / "camera_hour.csv"
RAW_DETECTIONS_CSV: Path = RAW_DIR / "detections_clean.csv"

OPTIONAL_CLUSTERS_CSV: Path = RAW_DIR / "camera_clusters.csv"
OPTIONAL_YOLO_ACCURACY_CSV: Path = RAW_DIR / "yolo_accuracy.csv"

# ---------------------------------------------------------------------------
# External Data Intermediate Files (3 required sources)
# ---------------------------------------------------------------------------
EXT_OPEN_METEO_RAW_JSON: Path = EXTERNAL_DIR / "open_meteo_raw.json"
EXT_OPEN_METEO_CSV: Path = EXTERNAL_DIR / "open_meteo_hourly.csv"

EXT_OSM_RAW_DIR: Path = EXTERNAL_DIR / "osm_raw"
EXT_OSM_POI_CSV: Path = EXTERNAL_DIR / "osm_camera_poi.csv"

EXT_SOURCE3_RAW_DIR: Path = EXTERNAL_DIR / "traffy_raw"
EXT_SOURCE3_CSV: Path = EXTERNAL_DIR / "source3_traffy.csv"

# ---------------------------------------------------------------------------
# Processed & Dashboard Export Files (UTF-8-SIG)
# ---------------------------------------------------------------------------
EXPORT_WEATHER_CSV: Path = PROCESSED_DIR / "weather.csv"
EXPORT_WEATHER_HOUR_CSV: Path = PROCESSED_DIR / "weather_hour.csv"
EXPORT_CAMERA_POI_CSV: Path = PROCESSED_DIR / "camera_poi.csv"
EXPORT_CAMERA_EXTERNAL_CSV: Path = PROCESSED_DIR / "camera_external.csv"
EXPORT_CAMERA_CONTEXT_CSV: Path = PROCESSED_DIR / "camera_context.csv"
MERGED_ANALYSIS_CSV: Path = PROCESSED_DIR / "merged_hourly.csv"

# ---------------------------------------------------------------------------
# Temporal & Domain Constants (verified against data/raw/camera_hour.csv)
# ---------------------------------------------------------------------------
START_DATE: str = "2026-08-25"
END_DATE: str = "2026-08-31"
TIMEZONE: str = "Asia/Bangkok"

ACTIVE_HOURS: tuple[int, ...] = tuple(range(6, 22))  # Hours 6..21 (hour 21 is always low_coverage=1)
DAY_HOURS: tuple[int, ...] = tuple(range(7, 18))     # light == "day"
TWILIGHT_HOURS: tuple[int, ...] = (6, 18)            # light == "twilight"
NIGHT_HOURS: tuple[int, ...] = (19, 20, 21)          # light == "night"

PRIMARY_LIGHT: str = "day"
SECONDARY_LIGHTS: tuple[str, ...] = ("twilight", "night")

# Rain thresholds (0.5 mm/hr matches Tech 3's app.py RAIN_MM = 0.5)
RAIN_THRESHOLD_MM: float = 0.5
HEAVY_RAIN_THRESHOLD_MM: float = 2.0
RAIN_SENSITIVITY_THRESHOLDS_MM: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0)

# ---------------------------------------------------------------------------
# Schema, Privacy, Spatial & Visualization Constants
# ---------------------------------------------------------------------------
CSV_ENCODING: str = "utf-8-sig"
DROP_PII_COLUMNS: tuple[str, ...] = ("ip_address",)

JOIN_KEYS_HOURLY: tuple[str, ...] = ("camera_id", "date", "hour")
JOIN_KEYS_CAMERA: tuple[str, ...] = ("camera_id",)
VEHICLE_MEAN_COLS: tuple[str, ...] = (
    "mean_car",
    "mean_motorcycle",
    "mean_bus",
    "mean_truck",
)

# Bangkok coordinate sanity bounds (actual cameras: lat 13.698-13.824, lon 100.395-100.630)
BKK_LAT_BOUNDS: tuple[float, float] = (13.45, 14.00)
BKK_LON_BOUNDS: tuple[float, float] = (100.30, 100.95)

OSM_SEARCH_RADIUS_M: int = 500
OSM_ROAD_RADIUS_M: int = 100

FIGURE_DPI: int = 300
RANDOM_SEED: int = 42


def ensure_directories() -> None:
    """Create all project data and output directories if they do not exist."""
    for path in (
        RAW_DIR,
        EXTERNAL_DIR,
        EXT_OSM_RAW_DIR,
        EXT_SOURCE3_RAW_DIR,
        PROCESSED_DIR,
        FIGURES_DIR,
        TABLES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a module logger with consistent formatting."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger

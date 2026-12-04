"""Source 3: Fetch Bangkok citizen flood & traffic complaints from Traffy Fondue API.

Provider: Traffy Fondue Public GeoJSON API (Team Chadchart / BMA)
Endpoint: ``https://publicapi.traffy.in.th/share/teamchadchart/geojson``

API Note (verified live):
  Traffy Fondue stopped populating ``problem_type_abdul`` (auto-tagger) after Nov 2025
  on 2026 tickets, so 2026 queries use the API's ``text=`` full-text filter:
    - Rainy-season chronic flood/waterlogging (``2026-06-01`` to ``2026-08-31`` BKK,
      zero future leakage past the CCTV study week): ``น้ำท่วม`` ∪ ``น้ำขัง``.
    - Study-week active flood subset (``2026-08-25`` to ``2026-08-31`` BKK): sliced
      directly from the deduplicated season flood records.
    - Study-week traffic/congestion (``2026-08-25`` to ``2026-08-31`` BKK):
      ``รถติด`` ∪ ``จราจร``.

Outputs:
  - ``data/external/traffy_raw/{query_key}.json`` (raw paginated API cache)
  - ``data/external/source3_traffy.csv`` (100 rows, UTF-8-SIG)
  - ``data/processed/camera_external.csv`` (100 rows, UTF-8-SIG, camera + Source 3)
  - ``data/processed/camera_context.csv`` (100 rows, UTF-8-SIG, combined cameras +
    OSM POI + Source 3 + balanced binary analysis flags + metadata anomaly flag)

Usage:
    python -m src.scraping.fetch_source3
    python -m src.scraping.fetch_source3 --use-cache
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
    DROP_PII_COLUMNS,
    END_DATE,
    EXPORT_CAMERA_CONTEXT_CSV,
    EXPORT_CAMERA_EXTERNAL_CSV,
    EXT_OSM_POI_CSV,
    EXT_SOURCE3_CSV,
    EXT_SOURCE3_RAW_DIR,
    RAW_CAMERAS_CSV,
    START_DATE,
    TIMEZONE,
    ensure_directories,
    setup_logging,
)

LOGGER = setup_logging(__name__)

TRAFFY_GEOJSON_URL: str = "https://publicapi.traffy.in.th/share/teamchadchart/geojson"
USER_AGENT: str = "DSDE-CEDT-Bangkok-CCTV-Project/1.0 (academic-research)"
EARTH_RADIUS_M: float = 6_371_000.0

# Known metadata anomaly flagged during Source 2 inspection:
# Camera 1188 has name_en='Ratchathewi Intersection' while coordinates are on an outer western Bangkok trunk road.
KNOWN_ANOMALY_CAMERA_IDS: frozenset[int] = frozenset({1188})


def load_cameras(cameras_path: Path) -> pd.DataFrame:
    """Load and validate camera metadata from cameras.csv (dropping PII if present)."""
    if not cameras_path.exists():
        raise FileNotFoundError(f"Camera metadata file not found: {cameras_path}")

    df = pd.read_csv(cameras_path)
    drop_cols = [c for c in DROP_PII_COLUMNS if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    required = {"camera_id", "latitude", "longitude", "name_th", "name_en"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {cameras_path}: {sorted(missing)}")

    df["camera_id"] = df["camera_id"].astype(int)
    df = df.sort_values("camera_id").reset_index(drop=True)
    return df


def _haversine_matrix_m(
    cam_lats: np.ndarray,
    cam_lons: np.ndarray,
    feat_lats: np.ndarray,
    feat_lons: np.ndarray,
) -> np.ndarray:
    """Compute pairwise Haversine distance matrix (n_cameras × n_features) in meters."""
    if len(feat_lats) == 0:
        return np.empty((len(cam_lats), 0), dtype=np.float64)

    lat1 = np.radians(cam_lats)[:, None]
    lon1 = np.radians(cam_lons)[:, None]
    lat2 = np.radians(feat_lats)[None, :]
    lon2 = np.radians(feat_lons)[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def fetch_traffy_query(
    session: requests.Session,
    query_key: str,
    text_term: str,
    start_date: str,
    end_date: str,
    page_size: int = 1000,
    delay: float = 1.0,
    timeout: int = 30,
    max_retries: int = 4,
    max_records: int = 25000,
) -> dict[str, Any]:
    """Fetch all paginated GeoJSON features for a Traffy Fondue text query."""
    all_features: list[dict[str, Any]] = []
    offset = 0
    reported_total: int | None = None

    while True:
        params = {
            "start": start_date,
            "end": end_date,
            "text": text_term,
            "limit": page_size,
            "offset": offset,
        }
        payload: dict[str, Any] | None = None
        last_err: str = "Unknown error"

        for attempt in range(max_retries + 1):
            try:
                resp = session.get(TRAFFY_GEOJSON_URL, params=params, timeout=timeout)
                if resp.status_code in (200, 201):
                    payload = resp.json()
                    break
                last_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    wait_s = 2.0 * (2**attempt)
                    LOGGER.warning(
                        "[%s] offset=%d %s; retrying in %.1fs...",
                        query_key,
                        offset,
                        last_err,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Traffy Fondue API error for [{query_key}]: {last_err}")
            except (requests.RequestException, ValueError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries:
                    wait_s = 2.0 * (2**attempt)
                    LOGGER.warning(
                        "[%s] offset=%d %s; retrying in %.1fs...",
                        query_key,
                        offset,
                        last_err,
                        wait_s,
                    )
                    time.sleep(wait_s)
                else:
                    raise RuntimeError(f"Traffy Fondue request failed for [{query_key}]: {last_err}") from exc

        assert payload is not None
        features = payload.get("features") or []
        if reported_total is None and payload.get("total") is not None:
            reported_total = int(payload["total"])

        all_features.extend(features)
        LOGGER.info(
            "Fetched [%s] text='%s' | offset=%d | page=%d | accumulated=%d / total=%s",
            query_key,
            text_term,
            offset,
            len(features),
            len(all_features),
            reported_total,
        )

        if len(features) < page_size:
            break
        offset += page_size
        if reported_total is not None and offset >= reported_total:
            break
        if len(all_features) >= max_records:
            LOGGER.warning("[%s] Reached safety cap max_records=%d; stopping pagination.", query_key, max_records)
            break
        if delay > 0:
            time.sleep(delay)

    return {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": TRAFFY_GEOJSON_URL,
        "query_key": query_key,
        "text": text_term,
        "start_date": start_date,
        "end_date": end_date,
        "reported_total": reported_total,
        "fetched_count": len(all_features),
        "features": all_features,
    }


def load_or_fetch_queries(
    query_specs: list[dict[str, str]],
    raw_dir: Path,
    page_size: int,
    delay: float,
    use_cache: bool,
) -> dict[str, dict[str, Any]]:
    """Load cached Traffy Fondue JSON payloads or fetch them live."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    payloads: dict[str, dict[str, Any]] = {}

    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})
        for idx, spec in enumerate(query_specs, start=1):
            key = spec["key"]
            cache_path = raw_dir / f"{key}.json"
            if use_cache:
                if not cache_path.exists():
                    raise FileNotFoundError(f"Cache file not found for --use-cache: {cache_path}")
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                LOGGER.info(
                    "Loaded cached Traffy [%s] <- %s | features=%d (%.1f KB)",
                    key,
                    cache_path,
                    len(data.get("features", [])),
                    cache_path.stat().st_size / 1024,
                )
            else:
                data = fetch_traffy_query(
                    session=session,
                    query_key=key,
                    text_term=spec["text"],
                    start_date=spec["start"],
                    end_date=spec["end"],
                    page_size=page_size,
                    delay=delay,
                )
                cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                LOGGER.info(
                    "Cached Traffy [%s] -> %s | features=%d (%.1f KB)",
                    key,
                    cache_path,
                    len(data.get("features", [])),
                    cache_path.stat().st_size / 1024,
                )
                if idx < len(query_specs) and delay > 0:
                    time.sleep(delay)
            payloads[key] = data

    return payloads


def parse_traffy_features(
    feature_lists: list[list[dict[str, Any]]],
    date_min_bkk: str,
    date_max_bkk: str,
    label: str,
) -> pd.DataFrame:
    """Parse, validate Bangkok coords, convert UTC->Asia/Bangkok, deduplicate by ticket_id."""
    rows: list[dict[str, Any]] = []
    raw_total = 0
    bad_coords = 0

    for feats in feature_lists:
        raw_total += len(feats)
        for f in feats:
            geom = f.get("geometry") or {}
            coords = geom.get("coordinates")
            props = f.get("properties") or {}
            if not coords or len(coords) < 2:
                bad_coords += 1
                continue
            try:
                lon = float(coords[0])
                lat = float(coords[1])
            except (TypeError, ValueError):
                bad_coords += 1
                continue

            if not (
                BKK_LAT_BOUNDS[0] <= lat <= BKK_LAT_BOUNDS[1]
                and BKK_LON_BOUNDS[0] <= lon <= BKK_LON_BOUNDS[1]
            ):
                bad_coords += 1
                continue

            rows.append(
                {
                    "ticket_id": str(props.get("ticket_id") or f"row_{len(rows)}"),
                    "lat": lat,
                    "lon": lon,
                    "timestamp_raw": props.get("timestamp"),
                    "state": props.get("state"),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        LOGGER.warning("[%s] No valid Bangkok records parsed (raw=%d, bad_coords=%d).", label, raw_total, bad_coords)
        return pd.DataFrame(columns=["ticket_id", "lat", "lon", "date_bkk", "state"])

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["ticket_id"]).copy()
    ts_utc = pd.to_datetime(df["timestamp_raw"], utc=True, errors="coerce")
    df = df[ts_utc.notna()].copy()
    ts_bkk = ts_utc[ts_utc.notna()].dt.tz_convert(TIMEZONE)
    df["date_bkk"] = ts_bkk.dt.strftime("%Y-%m-%d")

    in_window = df[(df["date_bkk"] >= date_min_bkk) & (df["date_bkk"] <= date_max_bkk)].reset_index(drop=True)
    LOGGER.info(
        "[%s] raw=%d | dropped_bad_or_outside_bkk=%d | unique_tickets=%d | in_window(%s..%s BKK)=%d",
        label,
        raw_total,
        bad_coords,
        len(df),
        date_min_bkk,
        date_max_bkk,
        len(in_window),
    )
    if before_dedup != len(df):
        LOGGER.info("[%s] Deduplicated %d overlapping ticket_id(s) across keyword queries.", label, before_dedup - len(df))
    return in_window[["ticket_id", "lat", "lon", "date_bkk", "state"]]


def assign_flood_risk_tier(counts: pd.Series) -> tuple[pd.Series, tuple[float, float]]:
    """Assign balanced Low / Medium / High tertile tiers based on 1km season flood counts."""
    q33 = float(counts.quantile(1.0 / 3.0))
    q67 = float(counts.quantile(2.0 / 3.0))

    if q33 == q67:
        # Fallback if quantiles tie heavily
        med = float(counts.median())
        tier = np.where(counts <= 0, "Low", np.where(counts <= med, "Medium", "High"))
        return pd.Series(tier, index=counts.index), (0.0, med)

    tier = np.where(counts <= q33, "Low", np.where(counts <= q67, "Medium", "High"))
    return pd.Series(tier, index=counts.index), (q33, q67)


def link_traffy_to_cameras(
    cameras_df: pd.DataFrame,
    season_flood_df: pd.DataFrame,
    week_flood_df: pd.DataFrame,
    week_traffic_df: pd.DataFrame,
) -> pd.DataFrame:
    """Spatially link Traffy Fondue flood & traffic points to the 100 cameras."""
    cam_lats = cameras_df["latitude"].to_numpy(dtype=np.float64)
    cam_lons = cameras_df["longitude"].to_numpy(dtype=np.float64)

    out = pd.DataFrame({"camera_id": cameras_df["camera_id"].to_numpy(dtype=int)})

    # 1. Rainy-season chronic flood complaints (2026-06-01..2026-08-31 BKK)
    if not season_flood_df.empty:
        d_sf = _haversine_matrix_m(
            cam_lats,
            cam_lons,
            season_flood_df["lat"].to_numpy(dtype=np.float64),
            season_flood_df["lon"].to_numpy(dtype=np.float64),
        )
        out["traffy_flood_season_500m"] = (d_sf <= 500.0).sum(axis=1).astype(int)
        out["traffy_flood_season_1km"] = (d_sf <= 1000.0).sum(axis=1).astype(int)
        out["nearest_traffy_flood_m"] = np.round(d_sf.min(axis=1), 1)
    else:
        out["traffy_flood_season_500m"] = 0
        out["traffy_flood_season_1km"] = 0
        out["nearest_traffy_flood_m"] = np.nan

    # 2. Study-week active flood complaints (2026-08-25..2026-08-31 BKK)
    if not week_flood_df.empty:
        d_wf = _haversine_matrix_m(
            cam_lats,
            cam_lons,
            week_flood_df["lat"].to_numpy(dtype=np.float64),
            week_flood_df["lon"].to_numpy(dtype=np.float64),
        )
        out["traffy_flood_week_500m"] = (d_wf <= 500.0).sum(axis=1).astype(int)
        out["traffy_flood_week_1km"] = (d_wf <= 1000.0).sum(axis=1).astype(int)
    else:
        out["traffy_flood_week_500m"] = 0
        out["traffy_flood_week_1km"] = 0

    # 3. Study-week traffic/congestion complaints (2026-08-25..2026-08-31 BKK)
    if not week_traffic_df.empty:
        d_wt = _haversine_matrix_m(
            cam_lats,
            cam_lons,
            week_traffic_df["lat"].to_numpy(dtype=np.float64),
            week_traffic_df["lon"].to_numpy(dtype=np.float64),
        )
        out["traffy_traffic_week_500m"] = (d_wt <= 500.0).sum(axis=1).astype(int)
        out["traffy_traffic_week_1km"] = (d_wt <= 1000.0).sum(axis=1).astype(int)
        out["nearest_traffy_traffic_m"] = np.round(d_wt.min(axis=1), 1)
    else:
        out["traffy_traffic_week_500m"] = 0
        out["traffy_traffic_week_1km"] = 0
        out["nearest_traffy_traffic_m"] = np.nan

    tiers, (c1, c2) = assign_flood_risk_tier(out["traffy_flood_season_1km"])
    out["flood_risk_tier"] = tiers
    LOGGER.info(
        "Assigned flood_risk_tier tertiles on traffy_flood_season_1km | Low <= %.1f | Medium <= %.1f | High > %.1f",
        c1,
        c2,
        c2,
    )
    return out


def build_camera_context(
    cameras_df: pd.DataFrame,
    osm_poi_path: Path,
    source3_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge cameras + OSM POI + Source 3 into Tech 3-ready camera_context.csv."""
    if not osm_poi_path.exists():
        raise FileNotFoundError(f"OSM camera POI file not found: {osm_poi_path} (run fetch_osm_poi first)")

    osm_df = pd.read_csv(osm_poi_path)
    osm_df["camera_id"] = osm_df["camera_id"].astype(int)

    base_cols = ["camera_id", "name_th", "name_en", "latitude", "longitude"]
    ctx = (
        cameras_df[base_cols]
        .merge(osm_df, on="camera_id", how="inner", validate="one_to_one")
        .merge(source3_df, on="camera_id", how="inner", validate="one_to_one")
    )

    # Balanced binary analysis flags for rain-impact slicing
    ctx["near_rail_500m"] = (ctx["rail_cnt_500m"] >= 1).astype(int)
    ctx["has_school_300m"] = (ctx["school_cnt_300m"] >= 1).astype(int)
    ctx["has_mall_300m"] = (ctx["mall_cnt_300m"] >= 1).astype(int)
    ctx["metadata_anomaly"] = ctx["camera_id"].isin(KNOWN_ANOMALY_CAMERA_IDS).astype(int)

    drop_cols = [c for c in DROP_PII_COLUMNS if c in ctx.columns]
    if drop_cols:
        ctx = ctx.drop(columns=drop_cols)

    return ctx


def validate_and_report(
    source3_df: pd.DataFrame,
    context_df: pd.DataFrame,
) -> None:
    """Validate outputs and log complete Source 3 & combined context summary."""
    assert len(source3_df) == 100, f"Expected 100 rows in source3_df, got {len(source3_df)}"
    assert len(context_df) == 100, f"Expected 100 rows in context_df, got {len(context_df)}"
    assert source3_df["camera_id"].isna().sum() == 0, "Missing camera_id in source3_df"
    assert source3_df["camera_id"].duplicated().sum() == 0, "Duplicate camera_id in source3_df"
    assert "ip_address" not in context_df.columns, "ip_address must not appear in camera_context.csv"

    numeric_cols = [
        "traffy_flood_season_500m",
        "traffy_flood_season_1km",
        "nearest_traffy_flood_m",
        "traffy_flood_week_500m",
        "traffy_flood_week_1km",
        "traffy_traffic_week_500m",
        "traffy_traffic_week_1km",
        "nearest_traffy_traffic_m",
    ]
    nulls = source3_df[numeric_cols + ["flood_risk_tier"]].isna().sum()
    if (nulls > 0).any():
        raise ValueError(f"Unexpected nulls in Source 3 features: {nulls[nulls > 0].to_dict()}")

    LOGGER.info("Validation PASSED | rows=100 | missing_camera_id=0 | numeric_nulls=0 | ip_address=absent")

    stats_rows = []
    for col in numeric_cols:
        s = source3_df[col]
        stats_rows.append(
            {
                "feature": col,
                "min": round(float(s.min()), 1),
                "median": round(float(s.median()), 1),
                "mean": round(float(s.mean()), 2),
                "max": round(float(s.max()), 1),
                "zeros": int((s == 0).sum()),
            }
        )
    LOGGER.info("\n=== Source 3 (Traffy Fondue) Feature Distribution ===\n%s", pd.DataFrame(stats_rows).to_string(index=False))

    LOGGER.info(
        "\n=== Flood Risk Tier Distribution (flood_risk_tier) ===\n%s",
        source3_df["flood_risk_tier"].value_counts().reindex(["Low", "Medium", "High"]).to_string(),
    )

    top5 = context_df.sort_values("traffy_flood_season_1km", ascending=False).head(5)[
        ["camera_id", "name_en", "traffy_flood_season_500m", "traffy_flood_season_1km", "traffy_flood_week_1km", "flood_risk_tier"]
    ]
    LOGGER.info("\n=== Top 5 Flood-Prone Cameras (Traffy Season 1km) ===\n%s", top5.to_string(index=False))

    LOGGER.info(
        "\n=== Combined camera_context.csv Balanced Slicing Features ===\n"
        "  near_rail_500m   : %s\n"
        "  has_school_300m  : %s\n"
        "  has_mall_300m    : %s\n"
        "  metadata_anomaly : %s (camera_id=%s)",
        context_df["near_rail_500m"].value_counts().sort_index().to_dict(),
        context_df["has_school_300m"].value_counts().sort_index().to_dict(),
        context_df["has_mall_300m"].value_counts().sort_index().to_dict(),
        context_df["metadata_anomaly"].value_counts().sort_index().to_dict(),
        sorted(context_df.loc[context_df["metadata_anomaly"] == 1, "camera_id"].tolist()),
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Fetch Source 3 external data (Traffy Fondue flood & traffic complaints) for 100 Bangkok CCTV cameras."
    )
    parser.add_argument(
        "--cameras",
        type=Path,
        default=RAW_CAMERAS_CSV,
        help=f"Path to cameras.csv (default: {RAW_CAMERAS_CSV})",
    )
    parser.add_argument(
        "--osm-poi",
        type=Path,
        default=EXT_OSM_POI_CSV,
        help=f"Path to Source 2 osm_camera_poi.csv (default: {EXT_OSM_POI_CSV})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXT_SOURCE3_CSV,
        help=f"Output Source 3 CSV (default: {EXT_SOURCE3_CSV})",
    )
    parser.add_argument(
        "--external-export",
        type=Path,
        default=EXPORT_CAMERA_EXTERNAL_CSV,
        help=f"Output processed camera_external.csv (default: {EXPORT_CAMERA_EXTERNAL_CSV})",
    )
    parser.add_argument(
        "--context-output",
        type=Path,
        default=EXPORT_CAMERA_CONTEXT_CSV,
        help=f"Output combined Tech 3 camera_context.csv (default: {EXPORT_CAMERA_CONTEXT_CSV})",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=EXT_SOURCE3_RAW_DIR,
        help=f"Directory to cache raw Traffy Fondue JSON files (default: {EXT_SOURCE3_RAW_DIR})",
    )
    parser.add_argument(
        "--season-start",
        type=str,
        default="2026-06-01",
        help="Start date (YYYY-MM-DD BKK) for rainy-season chronic flood index (default: 2026-06-01)",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=1000,
        help="Records per paginated API request (default: 1000)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to sleep between paginated requests (default: 1.0)",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Re-compute features from cached JSON files in --raw-dir without calling Traffy API",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    ensure_directories()
    LOGGER.info(
        "Starting Source 3 (Traffy Fondue) | url=%s | season=%s..%s | week=%s..%s | use_cache=%s",
        TRAFFY_GEOJSON_URL,
        args.season_start,
        END_DATE,
        START_DATE,
        END_DATE,
        args.use_cache,
    )

    cameras_df = load_cameras(args.cameras)

    # Pad API query bounds by ±1 day to cover UTC -> Asia/Bangkok (+7h) boundary cleanly
    season_query_start = (pd.to_datetime(args.season_start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    week_query_start = (pd.to_datetime(START_DATE) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    query_end = (pd.to_datetime(END_DATE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    query_specs = [
        {"key": "flood_namthuam", "text": "น้ำท่วม", "start": season_query_start, "end": query_end},
        {"key": "flood_namkhang", "text": "น้ำขัง", "start": season_query_start, "end": query_end},
        {"key": "traffic_rottid", "text": "รถติด", "start": week_query_start, "end": query_end},
        {"key": "traffic_jarajorn", "text": "จราจร", "start": week_query_start, "end": query_end},
    ]

    payloads = load_or_fetch_queries(
        query_specs=query_specs,
        raw_dir=args.raw_dir,
        page_size=args.page_size,
        delay=args.delay,
        use_cache=args.use_cache,
    )

    season_flood_df = parse_traffy_features(
        feature_lists=[
            payloads["flood_namthuam"].get("features", []),
            payloads["flood_namkhang"].get("features", []),
        ],
        date_min_bkk=args.season_start,
        date_max_bkk=END_DATE,
        label="Season Flood (น้ำท่วม ∪ น้ำขัง)",
    )
    week_flood_df = season_flood_df[
        (season_flood_df["date_bkk"] >= START_DATE) & (season_flood_df["date_bkk"] <= END_DATE)
    ].reset_index(drop=True)
    LOGGER.info(
        "[Study-Week Flood (%s..%s BKK)] sliced=%d unique tickets",
        START_DATE,
        END_DATE,
        len(week_flood_df),
    )

    week_traffic_df = parse_traffy_features(
        feature_lists=[
            payloads["traffic_rottid"].get("features", []),
            payloads["traffic_jarajorn"].get("features", []),
        ],
        date_min_bkk=START_DATE,
        date_max_bkk=END_DATE,
        label="Study-Week Traffic (รถติด ∪ จราจร)",
    )

    source3_df = link_traffy_to_cameras(
        cameras_df=cameras_df,
        season_flood_df=season_flood_df,
        week_flood_df=week_flood_df,
        week_traffic_df=week_traffic_df,
    )

    external_export_df = cameras_df[["camera_id", "name_th", "name_en", "latitude", "longitude"]].merge(
        source3_df,
        on="camera_id",
        how="inner",
        validate="one_to_one",
    )
    context_df = build_camera_context(
        cameras_df=cameras_df,
        osm_poi_path=args.osm_poi,
        source3_df=source3_df,
    )

    validate_and_report(source3_df=source3_df, context_df=context_df)

    for path, df, desc in [
        (args.output, source3_df, "Source 3 Traffy CSV"),
        (args.external_export, external_export_df, "Processed camera_external.csv"),
        (args.context_output, context_df, "Combined Tech 3 camera_context.csv"),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding=CSV_ENCODING)
        LOGGER.info("Saved %s -> %s (%d × %d)", desc, path, len(df), df.shape[1])

    LOGGER.info("Source 3 (Traffy Fondue) pipeline completed successfully.")


if __name__ == "__main__":
    main()

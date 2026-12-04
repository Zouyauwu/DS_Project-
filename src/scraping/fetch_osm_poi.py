"""Source 2: Fetch road context and nearby POIs from OpenStreetMap (Overpass API).

Computes a single padded bounding box covering all 100 Bangkok CCTV cameras,
runs 3 small thematic Overpass QL queries (roads, transit, POIs) with mirror
fallback and retry/backoff, caches raw JSON payloads in ``data/external/osm_raw/``,
and calculates exact spatial features using vectorized NumPy geometry.

Outputs:
  - ``data/external/osm_raw/{roads,transit,pois}.json`` (raw Overpass cache)
  - ``data/external/osm_camera_poi.csv`` (100 rows, UTF-8-SIG)
  - ``data/processed/camera_poi.csv`` (100 rows, UTF-8-SIG, Tech 3 dashboard export)

Usage:
    python -m src.scraping.fetch_osm_poi
    python -m src.scraping.fetch_osm_poi --use-cache
"""
from __future__ import annotations

import argparse
import json
import math
import time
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
    EXPORT_CAMERA_POI_CSV,
    EXT_OSM_POI_CSV,
    EXT_OSM_RAW_DIR,
    RAW_CAMERAS_CSV,
    ensure_directories,
    setup_logging,
)

LOGGER = setup_logging(__name__)

OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
USER_AGENT: str = "DSDE-CEDT-Bangkok-CCTV-Project/1.0 (academic-research)"

EARTH_RADIUS_M: float = 6_371_000.0
SCHOOL_AMENITIES: frozenset[str] = frozenset({"school", "university", "college", "kindergarten"})
MALL_SHOPS: frozenset[str] = frozenset({"mall", "department_store", "supermarket"})
COMMERCIAL_AMENITIES: frozenset[str] = frozenset(
    {
        "hospital",
        "clinic",
        "bank",
        "cinema",
        "theatre",
        "conference_centre",
        "courthouse",
        "townhall",
        "police",
        "post_office",
    }
)
COMMERCIAL_BUILDINGS: frozenset[str] = frozenset({"commercial", "office", "hospital"})
INACTIVE_RAIL_VALUES: frozenset[str] = frozenset({"disused", "abandoned", "proposed", "construction"})


def load_cameras(cameras_path: Path) -> pd.DataFrame:
    """Load and validate camera metadata from cameras.csv."""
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

    if df[["camera_id", "latitude", "longitude"]].isna().any().any():
        raise ValueError("Null values found in camera_id/latitude/longitude")
    if df["camera_id"].duplicated().any():
        raise ValueError("Duplicate camera_id values found in cameras.csv")

    lat_ok = df["latitude"].between(BKK_LAT_BOUNDS[0], BKK_LAT_BOUNDS[1]).all()
    lon_ok = df["longitude"].between(BKK_LON_BOUNDS[0], BKK_LON_BOUNDS[1]).all()
    if not (lat_ok and lon_ok):
        raise ValueError("Camera coordinates fall outside Bangkok sanity bounds")

    df["camera_id"] = df["camera_id"].astype(int)
    df = df.sort_values("camera_id").reset_index(drop=True)
    LOGGER.info(
        "Loaded %d cameras | lat=[%.5f, %.5f] | lon=[%.5f, %.5f]",
        len(df),
        df["latitude"].min(),
        df["latitude"].max(),
        df["longitude"].min(),
        df["longitude"].max(),
    )
    return df


def compute_padded_bbox(cameras_df: pd.DataFrame, pad_km: float) -> tuple[float, float, float, float]:
    """Compute (south, west, north, east) bounding box padded by ``pad_km`` kilometers."""
    min_lat = float(cameras_df["latitude"].min())
    max_lat = float(cameras_df["latitude"].max())
    min_lon = float(cameras_df["longitude"].min())
    max_lon = float(cameras_df["longitude"].max())
    mean_lat = 0.5 * (min_lat + max_lat)

    pad_lat = pad_km / 111.0
    pad_lon = pad_km / (111.32 * math.cos(math.radians(mean_lat)))
    return (
        round(min_lat - pad_lat, 5),
        round(min_lon - pad_lon, 5),
        round(max_lat + pad_lat, 5),
        round(max_lon + pad_lon, 5),
    )


def build_thematic_queries(
    bbox_main: tuple[float, float, float, float],
    bbox_rail: tuple[float, float, float, float],
) -> dict[str, str]:
    """Build 3 compact thematic Overpass QL queries (roads, transit, pois)."""
    s, w, n, e = bbox_main
    sr, wr, nr, er = bbox_rail
    b_main = f"{s},{w},{n},{e}"
    b_rail = f"{sr},{wr},{nr},{er}"

    roads_q = f"""
[out:json][timeout:120];
way["highway"~"^(motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link|tertiary|tertiary_link)$"]({b_main});
out tags geom;
""".strip()

    transit_q = f"""
[out:json][timeout:120];
(
  nwr["railway"="station"]({b_rail});
  nwr["public_transport"="station"]["station"~"^(subway|light_rail|monorail|train)$"]({b_rail});
  node["highway"="bus_stop"]({b_main});
  node["public_transport"="platform"]["bus"="yes"]({b_main});
);
out center tags;
""".strip()

    pois_q = f"""
[out:json][timeout:120];
(
  nwr["amenity"~"^(school|university|college|kindergarten)$"]({b_main});
  nwr["shop"~"^(mall|department_store|supermarket)$"]({b_main});
  nwr["amenity"="marketplace"]({b_main});
  nwr["amenity"~"^(hospital|clinic|bank|cinema|theatre|conference_centre|courthouse|townhall|police|post_office)$"]({b_main});
  nwr["office"]({b_main});
  nwr["tourism"="hotel"]({b_main});
  nwr["building"~"^(commercial|office|hospital)$"]({b_main});
);
out center tags;
""".strip()

    return {"roads": roads_q, "transit": transit_q, "pois": pois_q}


def fetch_overpass_query(
    session: requests.Session,
    query_name: str,
    query_ql: str,
    timeout: int = 120,
    max_attempts_per_endpoint: int = 2,
) -> dict[str, Any]:
    """Execute an Overpass QL query with mirror fallback and exponential backoff."""
    last_error: str = "Unknown error"
    for endpoint in OVERPASS_ENDPOINTS:
        for attempt in range(max_attempts_per_endpoint):
            try:
                LOGGER.info(
                    "Querying Overpass [%s] via %s (attempt %d/%d)...",
                    query_name,
                    endpoint,
                    attempt + 1,
                    max_attempts_per_endpoint,
                )
                resp = session.post(endpoint, data={"data": query_ql}, timeout=timeout)
                if resp.status_code == 200:
                    payload = resp.json()
                    if "elements" not in payload:
                        raise ValueError("Overpass JSON missing 'elements' key")
                    LOGGER.info(
                        "Overpass [%s] succeeded via %s | elements=%d",
                        query_name,
                        endpoint,
                        len(payload["elements"]),
                    )
                    return payload

                last_error = f"HTTP {resp.status_code} from {endpoint}: {resp.text[:250]}"
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait_s = 3.0 * (2**attempt)
                    LOGGER.warning("%s; retrying in %.1fs...", last_error, wait_s)
                    time.sleep(wait_s)
                    continue
                break
            except (requests.RequestException, ValueError) as exc:
                last_error = f"{type(exc).__name__} from {endpoint}: {exc}"
                wait_s = 3.0 * (2**attempt)
                LOGGER.warning("%s; retrying in %.1fs...", last_error, wait_s)
                time.sleep(wait_s)

        LOGGER.warning("Switching away from Overpass endpoint %s for [%s].", endpoint, query_name)

    raise RuntimeError(f"All Overpass endpoints failed for [{query_name}]. Last error: {last_error}")


def load_or_fetch_thematic_data(
    queries: dict[str, str],
    raw_dir: Path,
    use_cache: bool,
    delay: float,
) -> dict[str, dict[str, Any]]:
    """Load thematic Overpass JSONs from cache or fetch them cleanly."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    payloads: dict[str, dict[str, Any]] = {}

    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})
        query_items = list(queries.items())
        for idx, (name, ql) in enumerate(query_items, start=1):
            cache_path = raw_dir / f"{name}.json"
            if use_cache:
                if not cache_path.exists():
                    raise FileNotFoundError(f"Cache file not found for --use-cache: {cache_path}")
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                LOGGER.info(
                    "Loaded cached Overpass [%s] <- %s | elements=%d (%.1f KB)",
                    name,
                    cache_path,
                    len(payload.get("elements", [])),
                    cache_path.stat().st_size / 1024,
                )
            else:
                payload = fetch_overpass_query(session=session, query_name=name, query_ql=ql)
                cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                LOGGER.info(
                    "Cached Overpass [%s] -> %s (%.1f KB)",
                    name,
                    cache_path,
                    cache_path.stat().st_size / 1024,
                )
                if idx < len(query_items) and delay > 0:
                    time.sleep(delay)
            payloads[name] = payload

    return payloads


def _element_lat_lon(el: dict[str, Any]) -> tuple[float, float] | None:
    """Extract (lat, lon) from an Overpass node or center-bearing way/relation."""
    if "lat" in el and "lon" in el:
        return float(el["lat"]), float(el["lon"])
    center = el.get("center")
    if isinstance(center, dict) and "lat" in center and "lon" in center:
        return float(center["lat"]), float(center["lon"])
    return None


def _deduplicate_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate Overpass elements by (type, id)."""
    seen: set[tuple[str, int]] = set()
    unique: list[dict[str, Any]] = []
    for el in elements:
        key = (str(el.get("type", "")), int(el.get("id", -1)))
        if key not in seen:
            seen.add(key)
            unique.append(el)
    return unique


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


def normalize_highway_tag(raw_tag: str) -> str:
    """Normalize OSM *_link highway tags to their parent major road class."""
    return raw_tag[:-5] if raw_tag.endswith("_link") else raw_tag


def classify_road_class(highway_tag: str) -> str:
    """Map normalized OSM highway tag to a clean road_class bucket."""
    if highway_tag in ("motorway", "trunk"):
        return "Expressway / Trunk"
    if highway_tag == "primary":
        return "Primary Arterial"
    if highway_tag == "secondary":
        return "Secondary Arterial"
    return "Collector / Local"


def compute_nearest_roads(
    cameras_df: pd.DataFrame,
    road_elements: list[dict[str, Any]],
) -> pd.DataFrame:
    """Compute exact point-to-polyline-segment distance from each camera to nearest road."""
    lat0 = float(cameras_df["latitude"].mean())
    lon0 = float(cameras_df["longitude"].mean())
    m_per_deg_lat = 110_649.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))

    ax_list: list[float] = []
    ay_list: list[float] = []
    bx_list: list[float] = []
    by_list: list[float] = []
    seg_hw: list[str] = []
    seg_name: list[str] = []

    for el in _deduplicate_elements(road_elements):
        if el.get("type") != "way":
            continue
        geom = el.get("geometry")
        if not geom or len(geom) < 2:
            continue
        tags = el.get("tags", {})
        raw_hw = tags.get("highway")
        if not raw_hw:
            continue
        hw = normalize_highway_tag(str(raw_hw))
        rname = str(tags.get("name:en") or tags.get("name") or "")

        xs = [(pt["lon"] - lon0) * m_per_deg_lon for pt in geom]
        ys = [(pt["lat"] - lat0) * m_per_deg_lat for pt in geom]
        for i in range(len(geom) - 1):
            ax_list.append(xs[i])
            ay_list.append(ys[i])
            bx_list.append(xs[i + 1])
            by_list.append(ys[i + 1])
            seg_hw.append(hw)
            seg_name.append(rname)

    if not ax_list:
        raise RuntimeError("No valid road polyline segments parsed from Overpass roads payload")

    ax = np.asarray(ax_list, dtype=np.float64)
    ay = np.asarray(ay_list, dtype=np.float64)
    abx = np.asarray(bx_list, dtype=np.float64) - ax
    aby = np.asarray(by_list, dtype=np.float64) - ay
    ab_len_sq = abx * abx + aby * aby
    nonzero = ab_len_sq > 1e-9

    cam_x = (cameras_df["longitude"].to_numpy(dtype=np.float64) - lon0) * m_per_deg_lon
    cam_y = (cameras_df["latitude"].to_numpy(dtype=np.float64) - lat0) * m_per_deg_lat

    LOGGER.info("Computing point-to-segment road distances across %d segments...", len(ax))

    results: list[dict[str, Any]] = []
    for cid, px, py in zip(cameras_df["camera_id"].to_numpy(), cam_x, cam_y):
        apx = px - ax
        apy = py - ay
        t = np.zeros_like(ab_len_sq)
        t[nonzero] = (apx[nonzero] * abx[nonzero] + apy[nonzero] * aby[nonzero]) / ab_len_sq[nonzero]
        t = np.clip(t, 0.0, 1.0)
        dx = apx - t * abx
        dy = apy - t * aby
        dist_sq = dx * dx + dy * dy
        idx = int(np.argmin(dist_sq))
        hw = seg_hw[idx]
        results.append(
            {
                "camera_id": int(cid),
                "nearest_highway": hw,
                "road_class": classify_road_class(hw),
                "nearest_road_dist_m": round(float(math.sqrt(dist_sq[idx])), 1),
                "nearest_road_name": seg_name[idx],
            }
        )

    return pd.DataFrame(results)


def parse_transit_features(
    transit_elements: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract deduplicated rail stations and bus stops from Overpass transit payload."""
    unique_els = _deduplicate_elements(transit_elements)

    raw_rails: list[dict[str, Any]] = []
    bus_stops: list[dict[str, Any]] = []

    for el in unique_els:
        coords = _element_lat_lon(el)
        if coords is None:
            continue
        lat, lon = coords
        tags = el.get("tags", {})

        is_rail = (
            tags.get("railway") == "station"
            or (
                tags.get("public_transport") == "station"
                and tags.get("station") in {"subway", "light_rail", "monorail", "train"}
            )
        )
        if is_rail:
            if (
                tags.get("railway") in INACTIVE_RAIL_VALUES
                or tags.get("disused:railway")
                or tags.get("abandoned:railway")
                or tags.get("construction:railway")
                or tags.get("station") == "miniature"
            ):
                continue
            name_en = str(tags.get("name:en") or "").strip()
            name_th = str(tags.get("name") or "").strip()
            display_name = name_en or name_th or f"station_{el.get('id')}"
            norm_name = display_name.lower().replace("bts ", "").replace("mrt ", "").strip()
            raw_rails.append(
                {
                    "name": display_name,
                    "norm_name": norm_name,
                    "lat": lat,
                    "lon": lon,
                }
            )
            continue

        is_bus = (
            tags.get("highway") == "bus_stop"
            or (tags.get("public_transport") == "platform" and tags.get("bus") == "yes")
        )
        if is_bus:
            bus_stops.append({"lat": lat, "lon": lon})

    # Deduplicate co-located multi-node rail station objects (same normalized name or within 120m)
    kept_rails: list[dict[str, Any]] = []
    for st in raw_rails:
        is_dup = False
        for existing in kept_rails:
            dist = float(
                _haversine_matrix_m(
                    np.array([st["lat"]]),
                    np.array([st["lon"]]),
                    np.array([existing["lat"]]),
                    np.array([existing["lon"]]),
                )[0, 0]
            )
            if dist <= 120.0 or (st["norm_name"] == existing["norm_name"] and dist <= 400.0):
                is_dup = True
                break
        if not is_dup:
            kept_rails.append(st)

    rail_df = pd.DataFrame(kept_rails)
    bus_df = pd.DataFrame(bus_stops)
    LOGGER.info(
        "Parsed transit | raw_rail=%d -> deduplicated_rail=%d | bus_stops=%d",
        len(raw_rails),
        len(rail_df),
        len(bus_df),
    )
    return rail_df, bus_df


def parse_poi_features(poi_elements: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    """Extract mutually exclusive POI categories (school, mall, commercial) per unique OSM element."""
    unique_els = _deduplicate_elements(poi_elements)
    buckets: dict[str, list[dict[str, float]]] = {"school": [], "mall": [], "commercial": []}

    for el in unique_els:
        coords = _element_lat_lon(el)
        if coords is None:
            continue
        lat, lon = coords
        tags = el.get("tags", {})
        amenity = tags.get("amenity", "")
        shop = tags.get("shop", "")
        building = tags.get("building", "")

        if amenity in SCHOOL_AMENITIES:
            buckets["school"].append({"lat": lat, "lon": lon})
        elif shop in MALL_SHOPS or amenity == "marketplace":
            buckets["mall"].append({"lat": lat, "lon": lon})
        elif (
            amenity in COMMERCIAL_AMENITIES
            or "office" in tags
            or tags.get("tourism") == "hotel"
            or building in COMMERCIAL_BUILDINGS
        ):
            buckets["commercial"].append({"lat": lat, "lon": lon})

    poi_dfs = {k: pd.DataFrame(v) for k, v in buckets.items()}
    LOGGER.info(
        "Parsed POIs (deduplicated) | school=%d | mall=%d | commercial=%d",
        len(poi_dfs["school"]),
        len(poi_dfs["mall"]),
        len(poi_dfs["commercial"]),
    )
    return poi_dfs


def classify_area_context(row: pd.Series) -> str:
    """Assign a clean, mutually exclusive area_context label summarizing camera surroundings."""
    if (
        row["rail_cnt_500m"] >= 1
        or row["mall_cnt_500m"] >= 2
        or row["commercial_cnt_500m"] >= 15
    ):
        return "Transit / Commercial"
    if row["school_cnt_500m"] >= 2 or (
        row["school_cnt_500m"] >= 1 and row["school_cnt_500m"] >= row["mall_cnt_500m"]
    ):
        return "School / Institutional"
    if row["mall_cnt_500m"] >= 1 or row["commercial_cnt_500m"] >= 5:
        return "Mixed Commercial / Urban"
    return "Arterial / Residential"


def build_camera_poi_table(
    cameras_df: pd.DataFrame,
    road_df: pd.DataFrame,
    rail_df: pd.DataFrame,
    bus_df: pd.DataFrame,
    poi_dfs: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Combine road, transit, and POI spatial features into a 100-row camera table."""
    cam_lats = cameras_df["latitude"].to_numpy(dtype=np.float64)
    cam_lons = cameras_df["longitude"].to_numpy(dtype=np.float64)

    out = road_df.copy()

    # Rail transit distances & counts
    if rail_df.empty:
        raise RuntimeError("No rail stations found in padded bounding box")
    rail_dist = _haversine_matrix_m(
        cam_lats,
        cam_lons,
        rail_df["lat"].to_numpy(dtype=np.float64),
        rail_df["lon"].to_numpy(dtype=np.float64),
    )
    nearest_rail_idx = np.argmin(rail_dist, axis=1)
    out["nearest_rail_m"] = np.round(rail_dist[np.arange(len(cameras_df)), nearest_rail_idx], 1)
    out["nearest_rail_name"] = rail_df["name"].to_numpy()[nearest_rail_idx]
    out["rail_cnt_500m"] = (rail_dist <= 500.0).sum(axis=1).astype(int)

    # Bus stops within 300m
    if not bus_df.empty:
        bus_dist = _haversine_matrix_m(
            cam_lats,
            cam_lons,
            bus_df["lat"].to_numpy(dtype=np.float64),
            bus_df["lon"].to_numpy(dtype=np.float64),
        )
        out["bus_stop_cnt_300m"] = (bus_dist <= 300.0).sum(axis=1).astype(int)
    else:
        out["bus_stop_cnt_300m"] = 0

    # Key POIs within 300m and 500m
    for cat in ("school", "mall", "commercial"):
        pdf = poi_dfs[cat]
        if not pdf.empty:
            pdist = _haversine_matrix_m(
                cam_lats,
                cam_lons,
                pdf["lat"].to_numpy(dtype=np.float64),
                pdf["lon"].to_numpy(dtype=np.float64),
            )
            out[f"{cat}_cnt_300m"] = (pdist <= 300.0).sum(axis=1).astype(int)
            out[f"{cat}_cnt_500m"] = (pdist <= 500.0).sum(axis=1).astype(int)
        else:
            out[f"{cat}_cnt_300m"] = 0
            out[f"{cat}_cnt_500m"] = 0

    out["poi_total_300m"] = out["school_cnt_300m"] + out["mall_cnt_300m"] + out["commercial_cnt_300m"]
    out["poi_total_500m"] = out["school_cnt_500m"] + out["mall_cnt_500m"] + out["commercial_cnt_500m"]
    out["area_context"] = out.apply(classify_area_context, axis=1)

    return out


def validate_and_report(
    full_df: pd.DataFrame,
    dashboard_df: pd.DataFrame,
) -> None:
    """Validate outputs and log complete feature distribution summary."""
    assert len(full_df) == 100, f"Expected 100 rows, got {len(full_df)}"
    assert full_df["camera_id"].isna().sum() == 0, "Missing camera_id values"
    assert full_df["camera_id"].duplicated().sum() == 0, "Duplicate camera_id values"
    assert "ip_address" not in dashboard_df.columns, "ip_address must not appear in dashboard export"

    numeric_cols = [
        "nearest_road_dist_m",
        "nearest_rail_m",
        "rail_cnt_500m",
        "bus_stop_cnt_300m",
        "school_cnt_300m",
        "school_cnt_500m",
        "mall_cnt_300m",
        "mall_cnt_500m",
        "commercial_cnt_300m",
        "commercial_cnt_500m",
        "poi_total_300m",
        "poi_total_500m",
    ]
    nulls = full_df[numeric_cols + ["nearest_highway", "road_class", "area_context"]].isna().sum()
    if (nulls > 0).any():
        raise ValueError(f"Unexpected nulls in OSM features: {nulls[nulls > 0].to_dict()}")

    LOGGER.info("Validation PASSED | rows=%d | missing_camera_id=0 | numeric_nulls=0", len(full_df))

    LOGGER.info("\n=== Road Type Distribution (nearest_highway) ===\n%s", full_df["nearest_highway"].value_counts().to_string())
    LOGGER.info("\n=== Simplified Road Class Distribution (road_class) ===\n%s", full_df["road_class"].value_counts().to_string())
    LOGGER.info("\n=== Area Context Distribution (area_context) ===\n%s", full_df["area_context"].value_counts().to_string())

    stats_rows = []
    for col in numeric_cols:
        s = full_df[col]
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
    LOGGER.info("\n=== Spatial Feature Distribution Summary ===\n%s", pd.DataFrame(stats_rows).to_string(index=False))

    nearest_row = dashboard_df.loc[dashboard_df["nearest_rail_m"].idxmin()]
    farthest_row = dashboard_df.loc[dashboard_df["nearest_rail_m"].idxmax()]
    LOGGER.info(
        "Rail distance sanity check | nearest: cam %d (%s) -> %.1fm to %s | farthest: cam %d (%s) -> %.1fm to %s",
        int(nearest_row["camera_id"]),
        nearest_row["name_en"],
        float(nearest_row["nearest_rail_m"]),
        nearest_row["nearest_rail_name"],
        int(farthest_row["camera_id"]),
        farthest_row["name_en"],
        float(farthest_row["nearest_rail_m"]),
        farthest_row["nearest_rail_name"],
    )

    zero_300 = dashboard_df[dashboard_df["poi_total_300m"] == 0][
        ["camera_id", "name_en", "nearest_highway", "nearest_rail_m", "poi_total_500m"]
    ]
    zero_500 = dashboard_df[dashboard_df["poi_total_500m"] == 0][
        ["camera_id", "name_en", "nearest_highway", "nearest_rail_m", "bus_stop_cnt_300m"]
    ]
    LOGGER.info(
        "\n=== Cameras with 0 POIs within 300m (%d cameras) ===\n%s",
        len(zero_300),
        zero_300.to_string(index=False) if not zero_300.empty else "(none)",
    )
    LOGGER.info(
        "\n=== Cameras with 0 POIs within 500m (%d cameras) ===\n%s",
        len(zero_500),
        zero_500.to_string(index=False) if not zero_500.empty else "(none)",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Fetch road context and nearby POIs from OpenStreetMap (Overpass API) for 100 Bangkok CCTV cameras."
    )
    parser.add_argument(
        "--cameras",
        type=Path,
        default=RAW_CAMERAS_CSV,
        help=f"Path to cameras.csv (default: {RAW_CAMERAS_CSV})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXT_OSM_POI_CSV,
        help=f"Output full OSM POI CSV (default: {EXT_OSM_POI_CSV})",
    )
    parser.add_argument(
        "--dashboard-output",
        type=Path,
        default=EXPORT_CAMERA_POI_CSV,
        help=f"Output Tech 3 dashboard camera_poi.csv (default: {EXPORT_CAMERA_POI_CSV})",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=EXT_OSM_RAW_DIR,
        help=f"Directory to cache raw Overpass JSON files (default: {EXT_OSM_RAW_DIR})",
    )
    parser.add_argument(
        "--pad-km",
        type=float,
        default=1.2,
        help="Bounding-box padding in km for roads/POIs/bus stops (default: 1.2)",
    )
    parser.add_argument(
        "--rail-pad-km",
        type=float,
        default=5.0,
        help="Bounding-box padding in km for nearest rail station search (default: 5.0)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to sleep between thematic Overpass requests (default: 2.0)",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Re-compute features from cached JSON files in --raw-dir without calling Overpass API",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    ensure_directories()
    LOGGER.info(
        "Starting OSM POI & road fetch | cameras=%s | pad=%.1fkm | rail_pad=%.1fkm | use_cache=%s",
        args.cameras,
        args.pad_km,
        args.rail_pad_km,
        args.use_cache,
    )

    cameras_df = load_cameras(args.cameras)
    bbox_main = compute_padded_bbox(cameras_df, pad_km=args.pad_km)
    bbox_rail = compute_padded_bbox(cameras_df, pad_km=args.rail_pad_km)
    LOGGER.info("Padded main bbox (S,W,N,E): %s | rail bbox: %s", bbox_main, bbox_rail)

    queries = build_thematic_queries(bbox_main=bbox_main, bbox_rail=bbox_rail)
    payloads = load_or_fetch_thematic_data(
        queries=queries,
        raw_dir=args.raw_dir,
        use_cache=args.use_cache,
        delay=args.delay,
    )

    road_df = compute_nearest_roads(cameras_df, payloads["roads"].get("elements", []))

    # Optional residential fallback only if any camera is >100m from a major road
    far_cams = cameras_df.merge(road_df, on="camera_id")
    far_cams = far_cams[far_cams["nearest_road_dist_m"] > 100.0]
    if not far_cams.empty:
        LOGGER.info(
            "%d camera(s) are >100m from major roads; checking residential fallback...",
            len(far_cams),
        )
        around_clauses = "\n".join(
            f'  way["highway"="residential"](around:150,{row.latitude:.5f},{row.longitude:.5f});'
            for row in far_cams.itertuples(index=False)
        )
        fb_ql = f"[out:json][timeout:60];\n(\n{around_clauses}\n);\nout tags geom;"
        fb_payload = load_or_fetch_thematic_data(
            queries={"roads_residential_fallback": fb_ql},
            raw_dir=args.raw_dir,
            use_cache=args.use_cache,
            delay=0.0,
        )["roads_residential_fallback"]
        if fb_payload.get("elements"):
            fb_roads = compute_nearest_roads(far_cams[["camera_id", "latitude", "longitude"]], fb_payload["elements"])
            for row in fb_roads.itertuples(index=False):
                mask = road_df["camera_id"] == row.camera_id
                if float(row.nearest_road_dist_m) < float(road_df.loc[mask, "nearest_road_dist_m"].iloc[0]):
                    road_df.loc[mask, ["nearest_highway", "road_class", "nearest_road_dist_m", "nearest_road_name"]] = [
                        row.nearest_highway,
                        row.road_class,
                        row.nearest_road_dist_m,
                        row.nearest_road_name,
                    ]

    rail_df, bus_df = parse_transit_features(payloads["transit"].get("elements", []))
    poi_dfs = parse_poi_features(payloads["pois"].get("elements", []))

    full_df = build_camera_poi_table(
        cameras_df=cameras_df,
        road_df=road_df,
        rail_df=rail_df,
        bus_df=bus_df,
        poi_dfs=poi_dfs,
    )

    dashboard_df = cameras_df[["camera_id", "name_th", "name_en", "latitude", "longitude"]].merge(
        full_df,
        on="camera_id",
        how="inner",
    )

    validate_and_report(full_df=full_df, dashboard_df=dashboard_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(args.output, index=False, encoding=CSV_ENCODING)
    LOGGER.info("Saved full OSM camera POI CSV -> %s (%d rows)", args.output, len(full_df))

    args.dashboard_output.parent.mkdir(parents=True, exist_ok=True)
    dashboard_df.to_csv(args.dashboard_output, index=False, encoding=CSV_ENCODING)
    LOGGER.info("Saved Tech 3 dashboard camera_poi.csv -> %s (%d rows)", args.dashboard_output, len(dashboard_df))
    LOGGER.info("OSM POI pipeline completed successfully.")


if __name__ == "__main__":
    main()

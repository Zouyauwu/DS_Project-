"""Analyze how different types of Bangkok roads respond to rain.

Primary Controlled Design (resolving weekday/weekend Simpson's Paradox):
  - Filters to usable daytime rows (``light == 'day'``, ``low_coverage == 0``,
    ``total_index.notna()``) to minimize nighttime glare, low-light, and
    wet-road reflection bias in CCTV/YOLO counts.
  - Compares rain (``rain_mm >= 0.5``) vs. dry (``rain_mm < 0.5``) **within the
    exact same ``(camera_id, hour, is_weekend)``** (controlling simultaneously for
    camera angle/zoom, time of day, AND weekday vs. weekend baseline differences).
  - Unstratified ``(camera_id, hour)`` pairing is retained in ``robustness_checks.csv``
    explicitly as a Simpson's Paradox illustration.
  - Reports unbiased ratio-of-means ``% change`` alongside zero-inflation diagnostics
    (``n_dry_zero``, ``n_both_zero``) so sparse classes like ``mean_motorcycle`` are
    never distorted by ``dry == 0`` exclusions.
  - Aggregates paired deltas to the camera level (``n = 100`` independent cameras)
    for nonparametric cross-group tests (Mann-Whitney U / Kruskal-Wallis H), testing
    ``total_index``, ``mean_car``, and ``mean_motorcycle`` separately.

Outputs (``outputs/tables/``, UTF-8-SIG):
  - ``paired_day_camera_hour.csv``       (matched daytime camera × hour × is_weekend pairs)
  - ``camera_rain_impact_summary.csv``   (100-row per-camera controlled daytime summary)
  - ``overall_metrics_daytime.csv``      (overall, weekday-only, weekend-only across 7 metrics)
  - ``context_slicing_daytime.csv``      (road/flood/POI slicing on controlled all-daytime)
  - ``context_slicing_weekday.csv``      (road/flood/POI slicing on weekday-only)
  - ``temporal_slicing_daytime.csv``     (weekday vs weekend & time blocks overall + weekday-only)
  - ``robustness_checks.csv``            (Simpson's Paradox, thresholds, dose-response, light, anomalies)
  - ``camera_939_diagnostic.csv``        (date-by-date diagnostic for outlier Camera 939)

Usage:
    python -m src.analysis.analyze_rain_impact
    python -m src.analysis.analyze_rain_impact --rain-threshold 0.5
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    CSV_ENCODING,
    HEAVY_RAIN_THRESHOLD_MM,
    MERGED_ANALYSIS_CSV,
    OPTIONAL_YOLO_ACCURACY_CSV,
    PRIMARY_LIGHT,
    RAIN_SENSITIVITY_THRESHOLDS_MM,
    RAIN_THRESHOLD_MM,
    RANDOM_SEED,
    TABLES_DIR,
    ensure_directories,
    setup_logging,
)

LOGGER = setup_logging(__name__)

PRIMARY_PAIR_KEYS: tuple[str, ...] = ("camera_id", "hour", "is_weekend")
UNSTRATIFIED_PAIR_KEYS: tuple[str, ...] = ("camera_id", "hour")

METRICS: tuple[str, ...] = (
    "total_index",
    "mean_total",
    "mean_car",
    "mean_motorcycle",
    "mean_bus",
    "mean_truck",
    "mean_brightness",
)

CAMERA_META_COLS: tuple[str, ...] = (
    "name_th",
    "name_en",
    "latitude",
    "longitude",
    "nearest_highway",
    "road_class",
    "nearest_rail_m",
    "area_context",
    "traffy_flood_season_500m",
    "traffy_flood_season_1km",
    "flood_risk_tier",
    "near_rail_500m",
    "has_school_300m",
    "has_mall_300m",
    "metadata_anomaly",
)


def _safe_wilcoxon(values: pd.Series) -> float:
    """Two-sided Wilcoxon signed-rank test against 0, returning NaN on degenerate input."""
    arr = values.dropna().to_numpy(dtype=np.float64)
    if len(arr) < 2 or np.allclose(arr, 0.0):
        return float("nan")
    try:
        _, pval = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        return float(pval)
    except ValueError:
        return float("nan")


def _bootstrap_ci_mean(
    values: pd.Series,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Nonparametric percentile bootstrap 95% CI for the mean."""
    arr = values.dropna().to_numpy(dtype=np.float64)
    if len(arr) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _safe_group_test(groups: list[np.ndarray]) -> tuple[str, float, float]:
    """Run Mann-Whitney U (2 groups) or Kruskal-Wallis H (>=3 groups) safely."""
    valid = [g[~np.isnan(g)] for g in groups if len(g[~np.isnan(g)]) >= 2]
    if len(valid) < 2:
        return "insufficient_n", float("nan"), float("nan")
    if len(valid) == 2:
        try:
            stat, pval = stats.mannwhitneyu(valid[0], valid[1], alternative="two-sided")
            return "Mann-Whitney U", float(stat), float(pval)
        except ValueError:
            return "Mann-Whitney U", float("nan"), float("nan")
    try:
        stat, pval = stats.kruskal(*valid)
        return "Kruskal-Wallis H", float(stat), float(pval)
    except ValueError:
        return "Kruskal-Wallis H", float("nan"), float("nan")


def _ratio_pct(dry_vals: pd.Series, rain_vals: pd.Series) -> float:
    """Unbiased aggregate ratio-of-means percentage change: (mean_rain - mean_dry) / mean_dry * 100."""
    d_mean = float(dry_vals.mean())
    if np.isnan(d_mean) or d_mean <= 0:
        return float("nan")
    r_mean = float(rain_vals.mean())
    return (r_mean - d_mean) / d_mean * 100.0


def build_paired_table(
    df: pd.DataFrame,
    pair_keys: tuple[str, ...] = PRIMARY_PAIR_KEYS,
    threshold: float = RAIN_THRESHOLD_MM,
    metrics: tuple[str, ...] = METRICS,
    rain_mask_override: pd.Series | None = None,
    dry_mask_override: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute matched within-``pair_keys`` rain vs. dry deltas across ``metrics``."""
    work = df.copy()
    if rain_mask_override is not None and dry_mask_override is not None:
        work = work[rain_mask_override | dry_mask_override].copy()
        work["_cond"] = np.where(rain_mask_override.loc[work.index], "rain", "dry")
    else:
        work["_cond"] = np.where(work["rain_mm"] >= threshold, "rain", "dry")

    if work.empty:
        return pd.DataFrame()

    key_list = list(pair_keys)
    agg_dict: dict[str, Any] = {m: "mean" for m in metrics}
    agg_dict["date"] = "count"
    grouped = work.groupby(key_list + ["_cond"], as_index=False).agg(agg_dict)
    grouped = grouped.rename(columns={"date": "n_obs"})

    dry = grouped[grouped["_cond"] == "dry"].drop(columns=["_cond"])
    rain = grouped[grouped["_cond"] == "rain"].drop(columns=["_cond"])

    paired = dry.merge(rain, on=key_list, how="inner", suffixes=("_dry", "_rain"))
    if paired.empty:
        return paired

    for m in metrics:
        d_col = f"{m}_dry"
        r_col = f"{m}_rain"
        paired[f"delta_{m}"] = paired[r_col] - paired[d_col]
        paired[f"pct_{m}"] = np.where(
            paired[d_col] > 0,
            (paired[r_col] - paired[d_col]) / paired[d_col] * 100.0,
            np.nan,
        )

    meta_cols = [c for c in CAMERA_META_COLS if c in df.columns]
    extra_cluster_cols = [c for c in df.columns if "cluster" in c.lower() and c not in meta_cols]
    cam_meta = df[["camera_id"] + meta_cols + extra_cluster_cols].drop_duplicates(subset=["camera_id"])
    paired = paired.merge(cam_meta, on="camera_id", how="left", validate="many_to_one")
    return paired.sort_values(key_list).reset_index(drop=True)


def build_camera_impact_table(paired_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate matched paired deltas to 1 row per independent camera (n=100)."""
    if paired_df.empty:
        return pd.DataFrame()

    meta_cols = [c for c in CAMERA_META_COLS if c in paired_df.columns]
    extra_cluster_cols = [c for c in paired_df.columns if "cluster" in c.lower() and c not in meta_cols]

    agg_spec: dict[str, Any] = {
        "hour": "count",
        "n_obs_dry": "sum",
        "n_obs_rain": "sum",
    }
    for m in METRICS:
        agg_spec[f"{m}_dry"] = "mean"
        agg_spec[f"{m}_rain"] = "mean"
        agg_spec[f"delta_{m}"] = "mean"

    cam_df = paired_df.groupby("camera_id", as_index=False).agg(agg_spec)
    cam_df = cam_df.rename(columns={"hour": "n_paired_cells"})

    for m in METRICS:
        cam_df[f"ratio_pct_{m}"] = np.where(
            cam_df[f"{m}_dry"] > 0,
            (cam_df[f"{m}_rain"] - cam_df[f"{m}_dry"]) / cam_df[f"{m}_dry"] * 100.0,
            np.nan,
        )

    # Separate weekday vs weekend camera deltas when is_weekend is in paired_df
    if "is_weekend" in paired_df.columns:
        for wk_val, suffix in [(0, "weekday"), (1, "weekend")]:
            sub = paired_df[paired_df["is_weekend"] == wk_val]
            if not sub.empty:
                sub_cam = sub.groupby("camera_id", as_index=False).agg(
                    **{
                        f"n_{suffix}_pairs": ("hour", "count"),
                        f"delta_total_index_{suffix}": ("delta_total_index", "mean"),
                    }
                )
                cam_df = cam_df.merge(sub_cam, on="camera_id", how="left")

    cam_meta = paired_df[["camera_id"] + meta_cols + extra_cluster_cols].drop_duplicates(subset=["camera_id"])
    cam_df = cam_df.merge(cam_meta, on="camera_id", how="left", validate="one_to_one")
    return cam_df.sort_values("camera_id").reset_index(drop=True)


def compute_overall_metrics_table(
    paired_all: pd.DataFrame,
    cam_all: pd.DataFrame,
    paired_wk: pd.DataFrame,
    cam_wk: pd.DataFrame,
    paired_we: pd.DataFrame,
    cam_we: pd.DataFrame,
) -> pd.DataFrame:
    """Table 1: Overall, weekday-only, and weekend-only paired daytime metrics with zero diagnostics."""
    rows: list[dict[str, Any]] = []
    for scope, pdf, cdf in [
        ("controlled_all", paired_all, cam_all),
        ("weekday_only", paired_wk, cam_wk),
        ("weekend_only", paired_we, cam_we),
    ]:
        for m in METRICS:
            d_col = f"{m}_dry"
            r_col = f"{m}_rain"
            delta_col = f"delta_{m}"
            pct_col = f"pct_{m}"

            n_pairs = int(pdf[delta_col].notna().sum())
            n_dry_zero = int((pdf[d_col] == 0).sum())
            n_both_zero = int(((pdf[d_col] == 0) & (pdf[r_col] == 0)).sum())
            n_pct_valid = int(pdf[pct_col].notna().sum())
            nonzero_deltas = pdf.loc[~((pdf[d_col] == 0) & (pdf[r_col] == 0)), delta_col]

            ci_lo, ci_hi = _bootstrap_ci_mean(pdf[delta_col])
            cam_deltas = cdf[delta_col].dropna() if not cdf.empty else pd.Series(dtype=float)

            rows.append(
                {
                    "scope": scope,
                    "metric": m,
                    "n_pairs": n_pairs,
                    "n_both_zero": n_both_zero,
                    "n_dry_zero": n_dry_zero,
                    "n_pct_valid": n_pct_valid,
                    "dry_mean": round(float(pdf[d_col].mean()), 3),
                    "rain_mean": round(float(pdf[r_col].mean()), 3),
                    "mean_delta": round(float(pdf[delta_col].mean()), 4),
                    "median_delta": round(float(pdf[delta_col].median()), 4),
                    "median_delta_nonzero": round(float(nonzero_deltas.median()), 4) if len(nonzero_deltas) else np.nan,
                    "ci95_low_delta": round(ci_lo, 4),
                    "ci95_high_delta": round(ci_hi, 4),
                    "ratio_pct_change": round(_ratio_pct(pdf[d_col], pdf[r_col]), 2),
                    "median_pct_dry_gt0": round(float(pdf[pct_col].median()), 2) if n_pct_valid else np.nan,
                    "wilcoxon_p_pairs": _safe_wilcoxon(pdf[delta_col]),
                    "wilcoxon_p_cameras": _safe_wilcoxon(cam_deltas),
                    "pct_cameras_decrease": round(float((cam_deltas < 0).mean() * 100.0), 1) if len(cam_deltas) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_context_slicing_table(
    paired_df: pd.DataFrame,
    cam_df: pd.DataFrame,
    scope_label: str,
) -> pd.DataFrame:
    """Table 2: Camera-level road/flood/POI slicing testing total_index, car, and motorcycle separately."""
    slice_specs: list[tuple[str, list[Any] | None]] = [
        ("road_class", ["Primary Arterial", "Secondary Arterial", "Collector / Local", "Expressway / Trunk"]),
        ("flood_risk_tier", ["Low", "Medium", "High"]),
        ("near_rail_500m", [0, 1]),
        ("has_school_300m", [0, 1]),
        ("has_mall_300m", [0, 1]),
        ("area_context", None),
    ]
    for col in cam_df.columns:
        if "cluster" in col.lower():
            slice_specs.append((col, None))

    rows: list[dict[str, Any]] = []
    for var, order in slice_specs:
        if var not in cam_df.columns:
            continue
        levels = order if order is not None else sorted(cam_df[var].dropna().unique().tolist())
        levels = [lv for lv in levels if (cam_df[var] == lv).any()]

        idx_groups = [cam_df.loc[cam_df[var] == lv, "delta_total_index"].to_numpy(dtype=np.float64) for lv in levels]
        car_groups = [cam_df.loc[cam_df[var] == lv, "delta_mean_car"].to_numpy(dtype=np.float64) for lv in levels]
        moto_groups = [cam_df.loc[cam_df[var] == lv, "delta_mean_motorcycle"].to_numpy(dtype=np.float64) for lv in levels]

        t_name, _, p_idx = _safe_group_test(idx_groups)
        _, _, p_car = _safe_group_test(car_groups)
        _, _, p_moto = _safe_group_test(moto_groups)

        for lv in levels:
            sub_cam = cam_df[cam_df[var] == lv]
            sub_pair = paired_df[paired_df[var] == lv]
            rows.append(
                {
                    "scope": scope_label,
                    "slice_var": var,
                    "group": str(lv),
                    "n_cameras": int(len(sub_cam)),
                    "n_pairs": int(len(sub_pair)),
                    "mean_delta_idx": round(float(sub_cam["delta_total_index"].mean()), 4),
                    "median_delta_idx": round(float(sub_cam["delta_total_index"].median()), 4),
                    "ratio_pct_idx": round(_ratio_pct(sub_pair["total_index_dry"], sub_pair["total_index_rain"]), 2),
                    "wilcoxon_p_idx": _safe_wilcoxon(sub_cam["delta_total_index"]),
                    "ratio_pct_car": round(_ratio_pct(sub_pair["mean_car_dry"], sub_pair["mean_car_rain"]), 2),
                    "wilcoxon_p_car": _safe_wilcoxon(sub_cam["delta_mean_car"]),
                    "ratio_pct_moto": round(_ratio_pct(sub_pair["mean_motorcycle_dry"], sub_pair["mean_motorcycle_rain"]), 2),
                    "wilcoxon_p_moto": _safe_wilcoxon(sub_cam["delta_mean_motorcycle"]),
                    "group_test": t_name,
                    "test_p_idx": p_idx,
                    "test_p_car": p_car,
                    "test_p_moto": p_moto,
                }
            )
    return pd.DataFrame(rows)


def compute_temporal_slicing_table(
    day_usable_df: pd.DataFrame,
    threshold: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Table 3: Weekday vs. Weekend & Time-of-Day blocks (overall controlled + weekday-only)."""
    rows: list[dict[str, Any]] = []

    def _run_stratum_group(slice_var: str, strata: list[tuple[str, pd.DataFrame]]) -> None:
        idx_groups: list[np.ndarray] = []
        car_groups: list[np.ndarray] = []
        moto_groups: list[np.ndarray] = []
        recs: list[dict[str, Any]] = []

        for label, sub in strata:
            paired = build_paired_table(sub, pair_keys=PRIMARY_PAIR_KEYS, threshold=threshold)
            cam = build_camera_impact_table(paired)
            idx_groups.append(cam["delta_total_index"].to_numpy(dtype=np.float64) if not cam.empty else np.array([]))
            car_groups.append(cam["delta_mean_car"].to_numpy(dtype=np.float64) if not cam.empty else np.array([]))
            moto_groups.append(cam["delta_mean_motorcycle"].to_numpy(dtype=np.float64) if not cam.empty else np.array([]))
            recs.append(
                {
                    "slice_var": slice_var,
                    "group": label,
                    "n_cameras": int(len(cam)),
                    "n_pairs": int(len(paired)),
                    "mean_delta_idx": round(float(cam["delta_total_index"].mean()), 4) if not cam.empty else np.nan,
                    "median_delta_idx": round(float(cam["delta_total_index"].median()), 4) if not cam.empty else np.nan,
                    "ratio_pct_idx": round(_ratio_pct(paired["total_index_dry"], paired["total_index_rain"]), 2) if not paired.empty else np.nan,
                    "wilcoxon_p_idx": _safe_wilcoxon(cam["delta_total_index"]) if not cam.empty else np.nan,
                    "ratio_pct_car": round(_ratio_pct(paired["mean_car_dry"], paired["mean_car_rain"]), 2) if not paired.empty else np.nan,
                    "ratio_pct_moto": round(_ratio_pct(paired["mean_motorcycle_dry"], paired["mean_motorcycle_rain"]), 2) if not paired.empty else np.nan,
                    "wilcoxon_p_moto": _safe_wilcoxon(cam["delta_mean_motorcycle"]) if not cam.empty else np.nan,
                }
            )
        t_name, _, p_idx = _safe_group_test(idx_groups)
        _, _, p_car = _safe_group_test(car_groups)
        _, _, p_moto = _safe_group_test(moto_groups)
        for rec in recs:
            rec.update({"group_test": t_name, "test_p_idx": p_idx, "test_p_car": p_car, "test_p_moto": p_moto})
            rows.append(rec)

    # 1. Weekday vs Weekend
    _run_stratum_group(
        "is_weekend",
        [
            ("Weekday (Mon-Fri)", day_usable_df[day_usable_df["is_weekend"] == 0]),
            ("Weekend (Sat-Sun)", day_usable_df[day_usable_df["is_weekend"] == 1]),
        ],
    )

    tb_order = ["Morning Peak (07-09)", "Midday (10-15)", "Evening Commute (16-17)"]
    # 2. Time-of-day blocks (overall controlled)
    _run_stratum_group(
        "time_block_controlled_all",
        [(tb, day_usable_df[day_usable_df["time_block"] == tb]) for tb in tb_order],
    )

    # 3. Time-of-day blocks (weekday-only)
    wk_day = day_usable_df[day_usable_df["is_weekend"] == 0]
    _run_stratum_group(
        "time_block_weekday_only",
        [(tb, wk_day[wk_day["time_block"] == tb]) for tb in tb_order],
    )

    return pd.DataFrame(rows)


def _summarize_check(check_type: str, label: str, paired_df: pd.DataFrame) -> dict[str, Any]:
    """Build a uniform summary row for robustness_checks.csv."""
    if paired_df.empty:
        return {
            "check_type": check_type,
            "condition": label,
            "n_cameras": 0,
            "n_pairs": 0,
            "mean_delta_idx": np.nan,
            "median_delta_idx": np.nan,
            "ratio_pct_idx": np.nan,
            "ratio_pct_car": np.nan,
            "ratio_pct_moto": np.nan,
            "median_delta_brightness": np.nan,
            "wilcoxon_p_pairs": np.nan,
        }
    return {
        "check_type": check_type,
        "condition": label,
        "n_cameras": int(paired_df["camera_id"].nunique()),
        "n_pairs": int(len(paired_df)),
        "mean_delta_idx": round(float(paired_df["delta_total_index"].mean()), 4),
        "median_delta_idx": round(float(paired_df["delta_total_index"].median()), 4),
        "ratio_pct_idx": round(_ratio_pct(paired_df["total_index_dry"], paired_df["total_index_rain"]), 2),
        "ratio_pct_car": round(_ratio_pct(paired_df["mean_car_dry"], paired_df["mean_car_rain"]), 2),
        "ratio_pct_moto": round(_ratio_pct(paired_df["mean_motorcycle_dry"], paired_df["mean_motorcycle_rain"]), 2),
        "median_delta_brightness": round(float(paired_df["delta_mean_brightness"].median()), 2),
        "wilcoxon_p_pairs": _safe_wilcoxon(paired_df["delta_total_index"]),
    }


def compute_robustness_table(
    usable_df: pd.DataFrame,
    day_usable_df: pd.DataFrame,
    primary_threshold: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Table 4: Simpson's Paradox, threshold sensitivity, dose-response, light regimes, anomalies."""
    rows: list[dict[str, Any]] = []
    wk_day = day_usable_df[day_usable_df["is_weekend"] == 0]
    we_day = day_usable_df[day_usable_df["is_weekend"] == 1]

    # 1. Simpson's Paradox illustration: Unstratified vs Controlled
    rows.append(
        _summarize_check(
            "simpsons_paradox",
            "UNSTRATIFIED (camera_id, hour) [confounded by wknd mix]",
            build_paired_table(day_usable_df, pair_keys=UNSTRATIFIED_PAIR_KEYS, threshold=primary_threshold),
        )
    )
    rows.append(
        _summarize_check(
            "simpsons_paradox",
            "CONTROLLED (camera_id, hour, is_weekend) [PRIMARY]",
            build_paired_table(day_usable_df, pair_keys=PRIMARY_PAIR_KEYS, threshold=primary_threshold),
        )
    )
    rows.append(
        _summarize_check(
            "simpsons_paradox",
            "CONTROLLED weekday-only (Mon-Fri)",
            build_paired_table(wk_day, pair_keys=PRIMARY_PAIR_KEYS, threshold=primary_threshold),
        )
    )
    rows.append(
        _summarize_check(
            "simpsons_paradox",
            "CONTROLLED weekend-only (Sat-Sun)",
            build_paired_table(we_day, pair_keys=PRIMARY_PAIR_KEYS, threshold=primary_threshold),
        )
    )

    # 2. Threshold sensitivity under controlled (camera_id, hour, is_weekend)
    for thr in RAIN_SENSITIVITY_THRESHOLDS_MM:
        rows.append(
            _summarize_check(
                "threshold_controlled_all",
                f"day controlled rain >= {thr:g} mm/hr",
                build_paired_table(day_usable_df, pair_keys=PRIMARY_PAIR_KEYS, threshold=thr),
            )
        )
    for thr in RAIN_SENSITIVITY_THRESHOLDS_MM:
        rows.append(
            _summarize_check(
                "threshold_weekday_only",
                f"weekday controlled rain >= {thr:g} mm/hr",
                build_paired_table(wk_day, pair_keys=PRIMARY_PAIR_KEYS, threshold=thr),
            )
        )

    # 3. Rain intensity dose-response under controlled pairing (all-daytime & weekday-only)
    for tag, sub in [("dose_controlled_all", day_usable_df), ("dose_weekday_only", wk_day)]:
        dry_m = sub["rain_mm"] < primary_threshold
        light_m = (sub["rain_mm"] >= primary_threshold) & (sub["rain_mm"] < HEAVY_RAIN_THRESHOLD_MM)
        heavy_m = sub["rain_mm"] >= HEAVY_RAIN_THRESHOLD_MM
        rows.append(
            _summarize_check(
                tag,
                f"light ({primary_threshold:g}-<{HEAVY_RAIN_THRESHOLD_MM:g} mm) vs dry",
                build_paired_table(sub, pair_keys=PRIMARY_PAIR_KEYS, rain_mask_override=light_m, dry_mask_override=dry_m),
            )
        )
        rows.append(
            _summarize_check(
                tag,
                f"mod/heavy (>={HEAVY_RAIN_THRESHOLD_MM:g} mm) vs dry",
                build_paired_table(sub, pair_keys=PRIMARY_PAIR_KEYS, rain_mask_override=heavy_m, dry_mask_override=dry_m),
            )
        )

    # 4. Light regime comparison under controlled (camera_id, hour, is_weekend)
    for light_val, label in [
        ("day", "day (07-17, primary)"),
        ("twilight", "twilight (06, 18, secondary)"),
        ("night", "night (19-21, secondary - glare risk)"),
    ]:
        sub = usable_df[usable_df["light"] == light_val]
        rows.append(
            _summarize_check(
                "light_regime_controlled",
                label,
                build_paired_table(sub, pair_keys=PRIMARY_PAIR_KEYS, threshold=primary_threshold),
            )
        )

    # 5. Anomaly & outlier camera sensitivity (cam 1188 & cam 939)
    rows.append(
        _summarize_check(
            "anomaly_outlier_check",
            "all 100 cameras (controlled)",
            build_paired_table(day_usable_df, pair_keys=PRIMARY_PAIR_KEYS, threshold=primary_threshold),
        )
    )
    rows.append(
        _summarize_check(
            "anomaly_outlier_check",
            "excluding metadata anomaly cam 1188 (n=99)",
            build_paired_table(
                day_usable_df[day_usable_df["metadata_anomaly"] == 0],
                pair_keys=PRIMARY_PAIR_KEYS,
                threshold=primary_threshold,
            ),
        )
    )
    rows.append(
        _summarize_check(
            "anomaly_outlier_check",
            "excluding outlier surge cam 939 (n=99)",
            build_paired_table(
                day_usable_df[day_usable_df["camera_id"] != 939],
                pair_keys=PRIMARY_PAIR_KEYS,
                threshold=primary_threshold,
            ),
        )
    )

    return pd.DataFrame(rows)


def inspect_camera_939(
    day_usable_df: pd.DataFrame,
    threshold: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Diagnostic inspection of Camera 939 (Mahatthai Intersection) daytime behavior."""
    c939 = day_usable_df[day_usable_df["camera_id"] == 939].copy()
    if c939.empty:
        return pd.DataFrame()

    c939["is_rain_thr"] = (c939["rain_mm"] >= threshold).astype(int)
    daily = (
        c939.groupby(["date", "day_name", "is_weekend"], as_index=False)
        .agg(
            n_hours=("hour", "count"),
            n_rain_hours=("is_rain_thr", "sum"),
            max_rain_mm=("rain_mm", "max"),
            mean_total_index=("total_index", "mean"),
            mean_total=("mean_total", "mean"),
            mean_car=("mean_car", "mean"),
            mean_motorcycle=("mean_motorcycle", "mean"),
            mean_brightness=("mean_brightness", "mean"),
            mean_n_valid=("n_valid", "mean"),
        )
        .round(3)
    )

    split = (
        c939.groupby(["is_weekend", "is_rain_thr"], as_index=False)
        .agg(
            n_hours=("hour", "count"),
            mean_rain_mm=("rain_mm", "mean"),
            mean_total_index=("total_index", "mean"),
            median_total_index=("total_index", "median"),
            mean_car=("mean_car", "mean"),
            mean_motorcycle=("mean_motorcycle", "mean"),
            mean_brightness=("mean_brightness", "mean"),
        )
        .round(3)
    )
    LOGGER.info("\n=== Camera 939 (Mahatthai Intersection) Date-by-Date Daytime Diagnostic ===\n%s", daily.to_string(index=False))
    LOGGER.info("\n=== Camera 939 Rain vs Dry Split by is_weekend ===\n%s", split.to_string(index=False))
    return daily


def log_simpsons_paradox_decomposition(day_usable_df: pd.DataFrame, threshold: float) -> None:
    """Log the exact baseline means and rain shares explaining weekday/weekend Simpson's Paradox."""
    tmp = day_usable_df.copy()
    tmp["is_rain_thr"] = (tmp["rain_mm"] >= threshold).astype(int)
    rows = []
    for wk_val, label in [(0, "Weekday (Mon-Fri)"), (1, "Weekend (Sat-Sun)")]:
        sub = tmp[tmp["is_weekend"] == wk_val]
        dry = sub[sub["is_rain_thr"] == 0]
        rain = sub[sub["is_rain_thr"] == 1]
        rows.append(
            {
                "day_type": label,
                "n_rows": len(sub),
                "rain_share_pct": round(len(rain) / len(sub) * 100.0, 2),
                "dry_mean_idx": round(float(dry["total_index"].mean()), 3),
                "rain_mean_idx": round(float(rain["total_index"].mean()), 3),
                "raw_diff_idx": round(float(rain["total_index"].mean() - dry["total_index"].mean()), 4),
            }
        )
    LOGGER.info("\n=== Simpson's Paradox Decomposition (Daytime Usable Rows) ===\n%s", pd.DataFrame(rows).to_string(index=False))


def check_yolo_accuracy_hook(yolo_accuracy_path: Path, output_dir: Path) -> None:
    """Optional hook to export Tech 1 evaluate_labels.py accuracy caveats if present."""
    if yolo_accuracy_path.exists():
        ya = pd.read_csv(yolo_accuracy_path)
        out_path = output_dir / "yolo_accuracy_caveats.csv"
        ya.to_csv(out_path, index=False, encoding=CSV_ENCODING)
        LOGGER.info("Exported YOLO accuracy caveats -> %s\n%s", out_path, ya.to_string(index=False))
    else:
        LOGGER.info("YOLO accuracy hook: %s not present yet (hand-count evaluation pending from Tech 1).", yolo_accuracy_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run controlled within-(camera_id, hour, is_weekend) rain impact analysis."
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=MERGED_ANALYSIS_CSV,
        help=f"Path to merged_hourly.csv (default: {MERGED_ANALYSIS_CSV})",
    )
    parser.add_argument(
        "--yolo-accuracy",
        type=Path,
        default=OPTIONAL_YOLO_ACCURACY_CSV,
        help=f"Optional Tech 1 yolo_accuracy.csv (default: {OPTIONAL_YOLO_ACCURACY_CSV})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TABLES_DIR,
        help=f"Directory for summary CSV tables (default: {TABLES_DIR})",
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
    if not args.panel.exists():
        raise FileNotFoundError(f"Merged dataset not found: {args.panel} (run merge_datasets first)")

    LOGGER.info(
        "Starting controlled rain impact analysis | pair_keys=%s | primary_light=%s | threshold=%.2f mm/hr",
        PRIMARY_PAIR_KEYS,
        PRIMARY_LIGHT,
        args.rain_threshold,
    )

    df = pd.read_csv(args.panel)
    usable = df[(df["low_coverage"] == 0) & (df["total_index"].notna())].copy()
    day_usable = usable[usable["light"] == PRIMARY_LIGHT].copy()
    wk_day = day_usable[day_usable["is_weekend"] == 0].copy()
    we_day = day_usable[day_usable["is_weekend"] == 1].copy()

    log_simpsons_paradox_decomposition(day_usable, threshold=args.rain_threshold)

    # Primary controlled paired tables
    paired_all = build_paired_table(day_usable, pair_keys=PRIMARY_PAIR_KEYS, threshold=args.rain_threshold)
    cam_all = build_camera_impact_table(paired_all)

    paired_wk = build_paired_table(wk_day, pair_keys=PRIMARY_PAIR_KEYS, threshold=args.rain_threshold)
    cam_wk = build_camera_impact_table(paired_wk)

    paired_we = build_paired_table(we_day, pair_keys=PRIMARY_PAIR_KEYS, threshold=args.rain_threshold)
    cam_we = build_camera_impact_table(paired_we)

    overall_df = compute_overall_metrics_table(paired_all, cam_all, paired_wk, cam_wk, paired_we, cam_we)
    context_all_df = compute_context_slicing_table(paired_all, cam_all, scope_label="controlled_all")
    context_wk_df = compute_context_slicing_table(paired_wk, cam_wk, scope_label="weekday_only")
    temporal_df = compute_temporal_slicing_table(day_usable, threshold=args.rain_threshold)
    robustness_df = compute_robustness_table(usable, day_usable, primary_threshold=args.rain_threshold)
    c939_df = inspect_camera_939(day_usable, threshold=args.rain_threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("paired_day_camera_hour.csv", paired_all),
        ("camera_rain_impact_summary.csv", cam_all),
        ("overall_metrics_daytime.csv", overall_df),
        ("context_slicing_daytime.csv", context_all_df),
        ("context_slicing_weekday.csv", context_wk_df),
        ("temporal_slicing_daytime.csv", temporal_df),
        ("robustness_checks.csv", robustness_df),
        ("camera_939_diagnostic.csv", c939_df),
    ]
    for fname, table in outputs:
        out_path = args.output_dir / fname
        table.to_csv(out_path, index=False, encoding=CSV_ENCODING)
        LOGGER.info("Saved %s -> %s (%d × %d)", fname, out_path, len(table), table.shape[1])

    check_yolo_accuracy_hook(args.yolo_accuracy, args.output_dir)

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 200)
    LOGGER.info("\n=== 1. OVERALL CONTROLLED DAYTIME METRICS (camera_id, hour, is_weekend) ===\n%s", overall_df.to_string(index=False))
    LOGGER.info("\n=== 2A. CONTEXT SLICING — CONTROLLED ALL-DAYTIME (Camera-Level Tests on idx, car, moto) ===\n%s", context_all_df.to_string(index=False))
    LOGGER.info("\n=== 2B. CONTEXT SLICING — WEEKDAY-ONLY (Camera-Level Tests on idx, car, moto) ===\n%s", context_wk_df.to_string(index=False))
    LOGGER.info("\n=== 3. TEMPORAL SLICING (Weekday vs Weekend & Time Blocks) ===\n%s", temporal_df.to_string(index=False))
    LOGGER.info("\n=== 4. ROBUSTNESS, SIMPSON'S PARADOX & SECONDARY CHECKS ===\n%s", robustness_df.to_string(index=False))
    LOGGER.info("Controlled rain impact analysis completed successfully.")


if __name__ == "__main__":
    main()

"""Generate 5 publication-ready 300-DPI PNG charts for presentation slides.

Uses pure Matplotlib with slide-ready typography, colorblind-safe palette,
clean white background, zero-reference lines, and exact sample sizes + p-values.

Outputs (``outputs/figures/``):
  1. ``fig1_simpsons_paradox_weekday_weekend.png``
  2. ``fig2_rain_intensity_dose_response.png``
  3. ``fig3_road_and_context_slicing.png``
  4. ``fig4_day_vs_night_glare_bias.png``
  5. ``fig5_bangkok_spatial_rain_impact_map.png``

Usage:
    python -m src.analysis.plot_figures
    python -m src.analysis.plot_figures --dpi 300
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.analysis.analyze_rain_impact import (
    PRIMARY_PAIR_KEYS,
    UNSTRATIFIED_PAIR_KEYS,
    build_paired_table,
)
from src.config import (
    EXT_OSM_RAW_DIR,
    FIGURE_DPI,
    FIGURES_DIR,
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

# Colorblind-safe slide palette
TEAL = "#0F766E"
BLUE = "#1D4ED8"
CORAL = "#DC2626"
ORANGE = "#C2410C"
AMBER = "#D97706"
SLATE = "#64748B"
DARK = "#0F172A"
MUTED = "#475569"
GRID_COLOR = "#E2E8F0"
LIGHT_BG = "#F8FAFC"


def configure_plot_style() -> None:
    """Apply slide-ready, clean white Matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Tahoma", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "axes.titlesize": 13.0,
            "axes.titleweight": "bold",
            "axes.titlecolor": DARK,
            "axes.labelsize": 11.5,
            "axes.labelweight": "bold",
            "axes.labelcolor": DARK,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.fontsize": 10.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _fmt_p(p: float) -> str:
    """Format p-value concisely for chart annotations."""
    if np.isnan(p):
        return "p=n/a"
    if p < 0.0001:
        return "p<0.0001***"
    if p < 0.001:
        return f"p={p:.4f}***"
    if p < 0.01:
        return f"p={p:.4f}**"
    if p < 0.05:
        return f"p={p:.3f}*"
    return f"p={p:.2f} (ns)"


def _bootstrap_ratio_pct_ci(
    paired_df: pd.DataFrame,
    metric: str = "total_index",
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float, float]:
    """Return (ratio_pct, ci95_low, ci95_high) for unbiased ratio-of-means % change."""
    dry = paired_df[f"{metric}_dry"].to_numpy(dtype=np.float64)
    rain = paired_df[f"{metric}_rain"].to_numpy(dtype=np.float64)
    mask = ~(np.isnan(dry) | np.isnan(rain))
    dry, rain = dry[mask], rain[mask]
    point = (rain.mean() - dry.mean()) / dry.mean() * 100.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dry), size=(n_boot, len(dry)))
    d_means = dry[idx].mean(axis=1)
    r_means = rain[idx].mean(axis=1)
    boot_pct = (r_means - d_means) / d_means * 100.0
    lo, hi = np.percentile(boot_pct, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def plot_fig1_simpsons_paradox(
    day_usable_df: pd.DataFrame,
    robustness_df: pd.DataFrame,
    output_path: Path,
    dpi: int = FIGURE_DPI,
) -> None:
    """Figure 1: 2-panel Simpson's Paradox & Controlled Weekday/Weekend comparison."""
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.2, 6.2),
        gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.30},
    )

    # --- Panel A: Why Naive Pooling Fails ---
    tmp = day_usable_df.copy()
    tmp["is_rain_thr"] = (tmp["rain_mm"] >= RAIN_THRESHOLD_MM).astype(int)
    labels_a = ["Weekday\n(Mon–Fri)\nn=5,306 hrs", "Weekend\n(Sat–Sun)\nn=2,200 hrs"]
    dry_means = [
        float(tmp.loc[(tmp["is_weekend"] == 0) & (tmp["is_rain_thr"] == 0), "total_index"].mean()),
        float(tmp.loc[(tmp["is_weekend"] == 1) & (tmp["is_rain_thr"] == 0), "total_index"].mean()),
    ]
    rain_shares = [
        float(tmp.loc[tmp["is_weekend"] == 0, "is_rain_thr"].mean() * 100.0),
        float(tmp.loc[tmp["is_weekend"] == 1, "is_rain_thr"].mean() * 100.0),
    ]

    x_a = np.arange(2)
    w_a = 0.34
    bars_base = ax1.bar(
        x_a - w_a / 2,
        dry_means,
        width=w_a,
        color="#3B82F6",
        alpha=0.88,
        edgecolor=DARK,
        linewidth=0.7,
        label="Dry Baseline total_index",
    )
    ax1.set_ylabel("Dry Baseline total_index", color="#1E40AF")
    ax1.set_ylim(0, 1.68)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontweight="bold")
    ax1.set_title("A. Why Naive Pooling Fails (Confounding Mechanism)", pad=12)

    for b, val in zip(bars_base, dry_means):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + 0.03,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1E3A8A",
        )

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(AMBER)
    ax1_r.spines["right"].set_linewidth(1.1)
    ax1_r.grid(False)
    bars_rain = ax1_r.bar(
        x_a + w_a / 2,
        rain_shares,
        width=w_a,
        color=AMBER,
        alpha=0.85,
        edgecolor=DARK,
        linewidth=0.7,
        label="Daytime Rain Share (≥0.5 mm/hr)",
    )
    ax1_r.set_ylabel("Daytime Rain Share (%)", color="#B45309")
    ax1_r.set_ylim(0, 64)
    ax1_r.tick_params(axis="y", colors="#B45309")

    for b, val in zip(bars_rain, rain_shares):
        ax1_r.text(
            b.get_x() + b.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#92400E",
        )

    ax1.text(
        0.5,
        0.96,
        "Weekends are quieter (−19% baseline)\nAND rained more (+7.0 pp) → pooling biases rain down",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=9.3,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF3C7", edgecolor=AMBER, lw=1.0),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=9.5)

    # --- Panel B: Naive vs Controlled Rain Shift ---
    wk_day = day_usable_df[day_usable_df["is_weekend"] == 0]
    we_day = day_usable_df[day_usable_df["is_weekend"] == 1]

    specs = [
        (
            "Naive Unstratified\n(cam, hour)\nn=986 pairs",
            build_paired_table(day_usable_df, pair_keys=UNSTRATIFIED_PAIR_KEYS, threshold=RAIN_THRESHOLD_MM),
            "UNSTRATIFIED (camera_id, hour) [confounded by wknd mix]",
            CORAL,
            "//",
        ),
        (
            "Controlled Primary\n(cam, hour, day-type)\nn=1,216 pairs",
            build_paired_table(day_usable_df, pair_keys=PRIMARY_PAIR_KEYS, threshold=RAIN_THRESHOLD_MM),
            "CONTROLLED (camera_id, hour, is_weekend) [PRIMARY]",
            TEAL,
            None,
        ),
        (
            "Controlled\nWeekday\nn=821 pairs",
            build_paired_table(wk_day, pair_keys=PRIMARY_PAIR_KEYS, threshold=RAIN_THRESHOLD_MM),
            "CONTROLLED weekday-only (Mon-Fri)",
            SLATE,
            None,
        ),
        (
            "Controlled\nWeekend\nn=395 pairs",
            build_paired_table(we_day, pair_keys=PRIMARY_PAIR_KEYS, threshold=RAIN_THRESHOLD_MM),
            "CONTROLLED weekend-only (Sat-Sun)",
            BLUE,
            None,
        ),
    ]

    x_b = np.arange(len(specs))
    vals_b, err_lo, err_hi, pvals_b = [], [], [], []
    for _, pdf, cond_key, _, _ in specs:
        pt, lo, hi = _bootstrap_ratio_pct_ci(pdf, metric="total_index")
        vals_b.append(pt)
        err_lo.append(max(0.0, pt - lo))
        err_hi.append(max(0.0, hi - pt))
        p_match = robustness_df.loc[robustness_df["condition"] == cond_key, "wilcoxon_p_pairs"]
        pvals_b.append(float(p_match.iloc[0]) if not p_match.empty else float("nan"))

    for i, (lbl, _, _, color, hatch) in enumerate(specs):
        ax2.bar(
            x_b[i],
            vals_b[i],
            width=0.56,
            color=color,
            alpha=0.88 if i > 0 else 0.78,
            edgecolor=DARK,
            linewidth=0.9,
            hatch=hatch,
        )

    ax2.errorbar(
        x_b,
        vals_b,
        yerr=[err_lo, err_hi],
        fmt="none",
        ecolor=DARK,
        elinewidth=1.4,
        capsize=5,
        capthick=1.4,
        zorder=5,
    )
    ax2.axhline(0, color=MUTED, linestyle="--", linewidth=1.2, zorder=2)
    ax2.axvline(0.5, color="#94A3B8", linestyle=":", linewidth=1.3)

    for i, (val, lo_e, hi_e, pval) in enumerate(zip(vals_b, err_lo, err_hi, pvals_b)):
        p_str = _fmt_p(pval)
        if val >= 0:
            y_pos = val + hi_e + 0.35
            va = "bottom"
        else:
            y_pos = val - lo_e - 0.35
            va = "top"
        tag = f"{val:+.2f}%\n{p_str}"
        if i == 0:
            tag = f"{val:+.2f}%\n(CONFOUNDED)"
        ax2.text(
            x_b[i],
            y_pos,
            tag,
            ha="center",
            va=va,
            fontsize=9.8,
            fontweight="bold",
            color=CORAL if i == 0 else DARK,
        )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([s[0] for s in specs], fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Rain vs. Dry Change in total_index (%)")
    ax2.set_ylim(-6.8, 14.0)
    ax2.set_title("B. Naive vs. Controlled Daytime Rain Shift (95% Bootstrap CI)", pad=12)

    fig.suptitle(
        "Simpson's Paradox in Bangkok Rain Data: Controlling for Day-Type Flips the Sign",
        fontsize=15.5,
        fontweight="bold",
        color=DARK,
        y=0.98,
    )
    fig.text(
        0.5,
        0.915,
        "Daytime usable hours (07:00–17:00, rain ≥ 0.5 mm/hr, n = 100 cameras) — ratio-of-means % change with Wilcoxon p-values",
        ha="center",
        fontsize=11.0,
        color=MUTED,
    )
    fig.subplots_adjust(top=0.82, bottom=0.22, left=0.06, right=0.97)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    LOGGER.info("Saved Figure 1 -> %s", output_path)


def plot_fig2_dose_response(
    day_usable_df: pd.DataFrame,
    robustness_df: pd.DataFrame,
    output_path: Path,
    dpi: int = FIGURE_DPI,
) -> None:
    """Figure 2: Rain intensity dose-response across rainfall thresholds (All Daytime vs Weekday-Only)."""
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    wk_day = day_usable_df[day_usable_df["is_weekend"] == 0]

    thresholds = list(RAIN_SENSITIVITY_THRESHOLDS_MM)
    x = np.arange(len(thresholds))
    x_labels = [
        "≥ 0.1 mm/hr\n(Trace+)",
        "≥ 0.5 mm/hr\n(Primary)",
        "≥ 1.0 mm/hr\n(Moderate+)",
        "≥ 2.0 mm/hr\n(Heavy)",
    ]

    def _extract_series(sub_df: pd.DataFrame, check_type: str) -> tuple[list[float], list[float], list[float], list[int], list[float]]:
        pts, lo_e, hi_e, ns, ps = [], [], [], [], []
        sub_rob = robustness_df[robustness_df["check_type"] == check_type]
        for thr in thresholds:
            pdf = build_paired_table(sub_df, pair_keys=PRIMARY_PAIR_KEYS, threshold=thr)
            pt, lo, hi = _bootstrap_ratio_pct_ci(pdf, metric="total_index")
            pts.append(pt)
            lo_e.append(max(0.0, pt - lo))
            hi_e.append(max(0.0, hi - pt))
            ns.append(len(pdf))
            row = sub_rob[sub_rob["condition"].str.contains(f">= {thr:g} mm/hr", regex=False)]
            ps.append(float(row["wilcoxon_p_pairs"].iloc[0]) if not row.empty else float("nan"))
        return pts, lo_e, hi_e, ns, ps

    all_pts, all_lo, all_hi, all_n, all_p = _extract_series(day_usable_df, "threshold_controlled_all")
    wk_pts, wk_lo, wk_hi, wk_n, wk_p = _extract_series(wk_day, "threshold_weekday_only")

    ax.axhspan(0, 9.5, color="#F0FDFA", alpha=0.55, zorder=0)
    ax.axhspan(-8.6, 0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.3, zorder=1)

    ax.text(3.38, 8.6, "Slowdown / Buildup in Frame (+)", ha="right", va="top", fontsize=9.8, color=TEAL, fontweight="bold")
    ax.text(-0.38, -8.0, "Net Trip Suppression (−)", ha="left", va="bottom", fontsize=9.8, color=CORAL, fontweight="bold")

    offset = 0.06
    ax.errorbar(
        x - offset,
        all_pts,
        yerr=[all_lo, all_hi],
        color=TEAL,
        marker="o",
        markersize=8.5,
        linewidth=2.4,
        capsize=4.5,
        capthick=1.3,
        label="All Daytime Controlled (camera × hour × day-type)",
        zorder=4,
    )
    ax.errorbar(
        x + offset,
        wk_pts,
        yerr=[wk_lo, wk_hi],
        color=ORANGE,
        marker="s",
        markersize=8.0,
        linewidth=2.4,
        linestyle="--",
        capsize=4.5,
        capthick=1.3,
        label="Weekday-Only Controlled (Mon–Fri commuters)",
        zorder=4,
    )

    for i in range(len(thresholds)):
        # All daytime labels above points
        ax.text(
            x[i] - offset,
            all_pts[i] + all_hi[i] + 0.35,
            f"{all_pts[i]:+.2f}%\n(n={all_n[i]:,})",
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
            color=TEAL,
        )
        # Weekday labels below points
        y_wk = wk_pts[i] - wk_lo[i] - 0.35
        ax.text(
            x[i] + offset,
            y_wk,
            f"{wk_pts[i]:+.2f}%\n(n={wk_n[i]:,})",
            ha="center",
            va="top",
            fontsize=9.3,
            fontweight="bold",
            color=ORANGE,
        )

    # Highlight weekday >= 1.0 mm/hr crossover (placed in clean open bottom-left space)
    ax.annotate(
        f"Weekday crossover to suppression:\n{wk_pts[2]:+.2f}% ({_fmt_p(wk_p[2])})",
        xy=(x[2] + offset, wk_pts[2]),
        xytext=(0.15, -5.9),
        fontsize=10.0,
        fontweight="bold",
        color=CORAL,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF", edgecolor=CORAL, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.5, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontweight="bold")
    ax.set_xlim(-0.48, 3.48)
    ax.set_ylim(-8.6, 9.2)
    ax.set_ylabel("Rain vs. Dry Change in total_index (%)")
    ax.set_xlabel("Rainfall Intensity Threshold (Open-Meteo Hourly Rain)")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.88), frameon=True)

    fig.suptitle(
        "Light Rain Slows Traffic Into Frames; Heavy Weekday Rain (≥1 mm/hr) Suppresses Trips",
        fontsize=14.8,
        fontweight="bold",
        color=DARK,
        y=0.97,
    )
    fig.text(
        0.5,
        0.91,
        "Unbiased ratio-of-means % change with 95% bootstrap CI under controlled (camera_id, hour, is_weekend) daytime pairing",
        ha="center",
        fontsize=10.5,
        color=MUTED,
    )
    fig.subplots_adjust(top=0.84, bottom=0.15, left=0.09, right=0.97)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    LOGGER.info("Saved Figure 2 -> %s", output_path)


def plot_fig3_road_and_context(
    context_all_df: pd.DataFrame,
    context_wk_df: pd.DataFrame,
    output_path: Path,
    dpi: int = FIGURE_DPI,
) -> None:
    """Figure 3: 3-panel Road Class, Traffy Flood-Risk Tier, and Weekday Mall Proximity."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(16.0, 6.0),
        gridspec_kw={"width_ratios": [1.2, 1.15, 0.95], "wspace": 0.25},
    )

    # --- Panel A: road_class (All Daytime, excl. n=2 Trunk for readable scale) ---
    rc = context_all_df[
        (context_all_df["slice_var"] == "road_class")
        & (context_all_df["group"].isin(["Primary Arterial", "Secondary Arterial", "Collector / Local"]))
    ].copy()
    rc_order = ["Primary Arterial", "Secondary Arterial", "Collector / Local"]
    rc = rc.set_index("group").loc[rc_order].reset_index()

    x1 = np.arange(len(rc))
    w1 = 0.35
    b1_tot = ax1.bar(
        x1 - w1 / 2,
        rc["ratio_pct_idx"],
        width=w1,
        color=BLUE,
        alpha=0.88,
        edgecolor=DARK,
        lw=0.7,
        label="total_index",
    )
    b1_moto = ax1.bar(
        x1 + w1 / 2,
        rc["ratio_pct_moto"],
        width=w1,
        color=[TEAL if v >= 0 else CORAL for v in rc["ratio_pct_moto"]],
        alpha=0.85,
        edgecolor=DARK,
        lw=0.7,
        label="mean_motorcycle",
    )
    ax1.axhline(0, color=MUTED, linestyle="--", lw=1.1)
    for b, v, p in zip(b1_tot, rc["ratio_pct_idx"], rc["wilcoxon_p_idx"]):
        star = "*" if p < 0.05 else ""
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + (0.45 if v >= 0 else -0.45),
            f"{v:+.1f}%{star}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color=DARK,
        )
    for b, v, p in zip(b1_moto, rc["ratio_pct_moto"], rc["wilcoxon_p_moto"]):
        star = "*" if p < 0.05 else ""
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + (0.45 if v >= 0 else -0.45),
            f"{v:+.1f}%{star}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color=TEAL if v >= 0 else CORAL,
        )

    ax1.set_xticks(x1)
    rc_labels = [
        f"Primary\nArterial\n(n={int(rc.loc[0, 'n_cameras'])})",
        f"Secondary\nArterial\n(n={int(rc.loc[1, 'n_cameras'])})",
        f"Collector /\nLocal\n(n={int(rc.loc[2, 'n_cameras'])})",
    ]
    ax1.set_xticklabels(rc_labels, fontsize=9.8, fontweight="bold")
    ax1.set_ylim(-12.0, 11.0)
    ax1.set_ylabel("Controlled Daytime Rain Change (%)")
    ax1.set_title("A. Road Class (OSM)", pad=12)
    ax1.legend(loc="upper right", fontsize=9.2)
    ax1.text(
        0.04,
        0.05,
        f"Motorcycle KW {_fmt_p(float(rc['test_p_moto'].iloc[0]))}\n(Excl. n=2 Expressway/Trunk)",
        transform=ax1.transAxes,
        fontsize=9.0,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#94A3B8", lw=0.8),
    )

    # --- Panel B: Traffy Fondue flood_risk_tier (All Daytime) ---
    fl = context_all_df[context_all_df["slice_var"] == "flood_risk_tier"].copy()
    fl = fl.set_index("group").loc[["Low", "Medium", "High"]].reset_index()

    x2 = np.arange(len(fl))
    w2 = 0.35
    b2_tot = ax2.bar(
        x2 - w2 / 2,
        fl["ratio_pct_idx"],
        width=w2,
        color=BLUE,
        alpha=0.88,
        edgecolor=DARK,
        lw=0.7,
        label="total_index",
    )
    b2_car = ax2.bar(
        x2 + w2 / 2,
        fl["ratio_pct_car"],
        width=w2,
        color=[AMBER if v >= 0 else CORAL for v in fl["ratio_pct_car"]],
        alpha=0.88,
        edgecolor=DARK,
        lw=0.7,
        label="mean_car",
    )
    ax2.axhline(0, color=MUTED, linestyle="--", lw=1.1)
    for b, v, p in zip(b2_tot, fl["ratio_pct_idx"], fl["wilcoxon_p_idx"]):
        star = "*" if p < 0.05 else ""
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + (0.28 if v >= 0 else -0.28),
            f"{v:+.1f}%{star}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color=DARK,
        )
    for b, v, p in zip(b2_car, fl["ratio_pct_car"], fl["wilcoxon_p_car"]):
        star = "*" if p < 0.05 else ""
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + (0.28 if v >= 0 else -0.28),
            f"{v:+.1f}%{star}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color="#92400E" if v >= 0 else CORAL,
        )

    fl_labels = [
        f"Low Risk\n(≤19 rpts)\nn={int(fl.loc[0, 'n_cameras'])}",
        f"Medium Risk\n(20–31 rpts)\nn={int(fl.loc[1, 'n_cameras'])}",
        f"High Risk\n(>31 rpts)\nn={int(fl.loc[2, 'n_cameras'])}",
    ]
    ax2.set_xticks(x2)
    ax2.set_xticklabels(fl_labels, fontsize=9.6, fontweight="bold")
    ax2.set_ylim(-5.2, 6.2)
    ax2.set_title("B. Chronic Flood Risk (Traffy Fondue)", pad=12)
    ax2.legend(loc="upper right", fontsize=9.2)
    ax2.text(
        0.04,
        0.05,
        f"Total KW {_fmt_p(float(fl['test_p_idx'].iloc[0]))}\nHigh-risk zones show car dip (−2.2%)",
        transform=ax2.transAxes,
        fontsize=9.0,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
    )

    # --- Panel C: Mall Proximity (Weekday vs All-Daytime Cars) ---
    mall_wk = context_wk_df[context_wk_df["slice_var"] == "has_mall_300m"].set_index("group").loc[["0", "1"]].reset_index()
    mall_all = context_all_df[context_all_df["slice_var"] == "has_mall_300m"].set_index("group").loc[["0", "1"]].reset_index()

    x3 = np.arange(2)
    w3 = 0.34
    b3_wk = ax3.bar(
        x3 - w3 / 2,
        mall_wk["ratio_pct_car"],
        width=w3,
        color=[CORAL if v < 0 else TEAL for v in mall_wk["ratio_pct_car"]],
        alpha=0.90,
        edgecolor=DARK,
        lw=0.7,
        label="Weekday Cars (Mon–Fri)",
    )
    b3_all = ax3.bar(
        x3 + w3 / 2,
        mall_all["ratio_pct_car"],
        width=w3,
        color=["#94A3B8", BLUE],
        alpha=0.85,
        edgecolor=DARK,
        lw=0.7,
        label="All-Daytime Cars",
    )
    ax3.axhline(0, color=MUTED, linestyle="--", lw=1.1)
    for b, v, p in zip(b3_wk, mall_wk["ratio_pct_car"], mall_wk["wilcoxon_p_car"]):
        star = "*" if p < 0.05 else ""
        ax3.text(
            b.get_x() + b.get_width() / 2,
            v + (0.20 if v >= 0 else -0.20),
            f"{v:+.2f}%{star}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color=CORAL if v < 0 else TEAL,
        )
    for b, v, p in zip(b3_all, mall_all["ratio_pct_car"], mall_all["wilcoxon_p_car"]):
        star = "*" if p < 0.05 else ""
        ax3.text(
            b.get_x() + b.get_width() / 2,
            v + (0.20 if v >= 0 else -0.20),
            f"{v:+.2f}%{star}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color=DARK,
        )

    ax3.set_xticks(x3)
    ax3.set_xticklabels(
        [
            f"No Mall ≤300m\n(n={int(mall_wk.loc[0, 'n_cameras'])})",
            f"Near Mall ≤300m\n(n={int(mall_wk.loc[1, 'n_cameras'])})",
        ],
        fontsize=9.8,
        fontweight="bold",
    )
    ax3.set_ylim(-4.0, 4.2)
    ax3.set_title("C. Mall Proximity (Car Shift)", pad=12)
    ax3.legend(loc="upper left", fontsize=9.0)
    ax3.text(
        0.04,
        0.05,
        f"Weekday Car MW {_fmt_p(float(mall_wk['test_p_car'].iloc[0]))}\nCars shift toward mall corridors",
        transform=ax3.transAxes,
        fontsize=9.0,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#5EEAD4", lw=0.8),
    )

    fig.suptitle(
        "How Different Bangkok Roads & Neighborhoods Respond to Daytime Rain",
        fontsize=15.5,
        fontweight="bold",
        color=DARK,
        y=0.98,
    )
    fig.text(
        0.5,
        0.915,
        "Unbiased ratio-of-means % change under controlled (camera_id, hour, is_weekend) pairing; camera-level independent tests (* within-group p < 0.05)",
        ha="center",
        fontsize=10.8,
        color=MUTED,
    )
    fig.subplots_adjust(top=0.82, bottom=0.17, left=0.055, right=0.985)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    LOGGER.info("Saved Figure 3 -> %s", output_path)


def plot_fig4_day_vs_night_glare(
    robustness_df: pd.DataFrame,
    yolo_accuracy_path: Path,
    output_path: Path,
    dpi: int = FIGURE_DPI,
) -> None:
    """Figure 4: Day vs Twilight vs Night glare/YOLO bias under controlled pairing."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    lr = robustness_df[robustness_df["check_type"] == "light_regime_controlled"].reset_index(drop=True)

    x = np.arange(len(lr))
    w = 0.25

    # Highlight nighttime glare risk region
    ax.axvspan(1.55, 2.48, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axhline(0, color=MUTED, linestyle="--", lw=1.3, zorder=1)

    series = [
        ("ratio_pct_idx", "total_index", BLUE, -w),
        ("ratio_pct_car", "mean_car", TEAL, 0.0),
        ("ratio_pct_moto", "mean_motorcycle", CORAL, w),
    ]

    for col, label, color, dx in series:
        vals = lr[col].to_numpy(dtype=np.float64)
        bars = ax.bar(
            x + dx,
            vals,
            width=w * 0.92,
            color=color,
            alpha=0.88,
            edgecolor=DARK,
            lw=0.7,
            label=label,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (1.1 if v >= 0 else -1.1),
                f"{v:+.1f}%",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9.5,
                fontweight="bold",
                color=color if v < 0 else DARK,
            )

    x_labels = [
        f"Daytime (07–17)\nPrimary • n={int(lr.loc[0, 'n_pairs']):,} pairs\nΔBrightness = {lr.loc[0, 'median_delta_brightness']:+.2f}",
        f"Twilight (06, 18)\nSecondary • n={int(lr.loc[1, 'n_pairs']):,} pairs\nΔBrightness = {lr.loc[1, 'median_delta_brightness']:+.2f}",
        f"Nighttime (19–21)\nGlare Risk • n={int(lr.loc[2, 'n_pairs']):,} pairs\nΔBrightness = {lr.loc[2, 'median_delta_brightness']:+.2f}",
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10.2, fontweight="bold")
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(-47.0, 19.0)
    ax.set_ylabel("Controlled Rain vs. Dry Change (%)")
    ax.legend(loc="upper left", ncol=3, frameon=True)

    # Callout pointing to nighttime collapse
    night_p = float(lr.loc[2, "wilcoxon_p_pairs"])
    ax.annotate(
        f"Nighttime Detection Collapse ({_fmt_p(night_p)})\n"
        f"total_index: −16.7% | motorcycles: −38.7%\n"
        f"Headlight glare, rain streaks & wet-asphalt reflections\n"
        f"severely degrade YOLO recall at night",
        xy=(2.0 + w, -38.74),
        xytext=(0.15, -36.5),
        fontsize=9.8,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFFFF", edgecolor=CORAL, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.6, connectionstyle="arc3,rad=0.12"),
        zorder=5,
    )

    # Optional YOLO accuracy hook
    if yolo_accuracy_path.exists():
        ya = pd.read_csv(yolo_accuracy_path)
        tot = ya[ya["vehicle"] == "total"]
        parts = [f"{r.condition}: {r.yolo_to_hand:.2f}" for r in tot.itertuples(index=False) if pd.notna(r.yolo_to_hand)]
        footnote = "Tech 1 Manual Hand-Count YOLO/Hand Recall Ratio — " + " | ".join(parts)
    else:
        footnote = "Note: Tech 1 manual hand-count accuracy check (data/raw/yolo_accuracy.csv) pending — auto-annotates once available."

    fig.suptitle(
        "Why Daytime Must Be Primary: Nighttime Rain Triggers an Artificial Detection Collapse",
        fontsize=14.8,
        fontweight="bold",
        color=DARK,
        y=0.97,
    )
    fig.text(
        0.5,
        0.91,
        "Controlled (camera_id, hour, is_weekend) rain shift (≥ 0.5 mm/hr) by lighting regime — unbiased ratio-of-means % change",
        ha="center",
        fontsize=10.5,
        color=MUTED,
    )
    fig.text(0.5, 0.015, footnote, ha="center", fontsize=9.2, style="italic", color=MUTED)
    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.09, right=0.97)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    LOGGER.info("Saved Figure 4 -> %s", output_path)


def _load_osm_road_segments(roads_json_path: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Parse cached OSM roads.json into major (motorway/trunk/primary) and minor (secondary/tertiary) polylines."""
    if not roads_json_path.exists():
        LOGGER.warning("OSM roads cache not found at %s; plotting map without road backdrop.", roads_json_path)
        return [], []

    data = json.loads(roads_json_path.read_text(encoding="utf-8"))
    major_lines: list[np.ndarray] = []
    minor_lines: list[np.ndarray] = []

    for el in data.get("elements", []):
        if el.get("type") != "way":
            continue
        geom = el.get("geometry")
        if not geom or len(geom) < 2:
            continue
        hw = str((el.get("tags") or {}).get("highway", ""))
        coords = np.array([(pt["lon"], pt["lat"]) for pt in geom], dtype=np.float64)
        if hw.startswith(("motorway", "trunk", "primary")):
            major_lines.append(coords)
        else:
            minor_lines.append(coords)
    return major_lines, minor_lines


def plot_fig5_spatial_map(
    cam_summary_df: pd.DataFrame,
    roads_json_path: Path,
    output_path: Path,
    dpi: int = FIGURE_DPI,
) -> None:
    """Figure 5: Bangkok spatial map of controlled daytime rain shift over OSM road backdrop."""
    fig, ax = plt.subplots(figsize=(11.8, 8.6))
    ax.set_facecolor("#F8FAFC")

    # 1. Subtle Bangkok OSM road network backdrop (from local cache, zero API calls)
    major_lines, minor_lines = _load_osm_road_segments(roads_json_path)
    if minor_lines:
        ax.add_collection(LineCollection(minor_lines, colors="#E2E8F0", linewidths=0.55, alpha=0.85, zorder=1))
    if major_lines:
        ax.add_collection(LineCollection(major_lines, colors="#CBD5E1", linewidths=1.05, alpha=0.95, zorder=2))

    # 2. Symmetric diverging colormap clipped to [-0.25, +0.25] so Cam 939 doesn't wash out colors
    cmap = LinearSegmentedColormap.from_list(
        "coral_white_teal",
        ["#991B1B", "#DC2626", "#FCA5A5", "#F8FAFC", "#5EEAD4", "#0F766E", "#115E59"],
    )
    norm = Normalize(vmin=-0.25, vmax=0.25)

    tier_styles = [
        ("Low", "o", 72, 0.9, "#334155", "Low Flood Risk (≤19 rpts, n=36)"),
        ("Medium", "s", 76, 1.0, "#1E293B", "Medium Flood Risk (20–31 rpts, n=31)"),
        ("High", "D", 92, 1.45, "#0F172A", "High Flood Risk (>31 rpts, n=33)"),
    ]

    sc_handle = None
    for tier, marker, size, lw, ec, _ in tier_styles:
        sub = cam_summary_df[cam_summary_df["flood_risk_tier"] == tier]
        sc_handle = ax.scatter(
            sub["longitude"],
            sub["latitude"],
            c=sub["delta_total_index"].clip(-0.25, 0.25),
            cmap=cmap,
            norm=norm,
            marker=marker,
            s=size,
            edgecolors=ec,
            linewidths=lw,
            alpha=0.95,
            zorder=4 if tier != "High" else 5,
        )

    # 3. Cleanly annotate Cam 939 (small-denominator outlier), Cam 1188 (metadata anomaly), Cam 395 (flood-zone drop)
    ann_specs = [
        (
            939,
            "Cam 939: Mahatthai Intersection\n(Δ=+1.03; small-denom. outlier,\nmedian ~0.33 veh/frame)",
            (-0.070, 0.044),
            "#0F766E",
        ),
        (
            1188,
            "Cam 1188: Metadata Anomaly\n('Ratchathewi' label at outer\nWest Bangkok trunk coords)",
            (0.015, -0.028),
            AMBER,
        ),
        (
            395,
            "Cam 395: Sao Chingcha\n(High flood risk; Δ=−0.23)",
            (-0.088, -0.025),
            CORAL,
        ),
    ]
    for cid, text, (dx, dy), color in ann_specs:
        row = cam_summary_df[cam_summary_df["camera_id"] == cid]
        if row.empty:
            continue
        lon = float(row["longitude"].iloc[0])
        lat = float(row["latitude"].iloc[0])
        ax.scatter([lon], [lat], s=180, facecolors="none", edgecolors=color, linewidths=2.2, zorder=6)
        ax.annotate(
            text,
            xy=(lon, lat),
            xytext=(lon + dx, lat + dy),
            fontsize=9.0,
            fontweight="bold",
            color=DARK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=color, lw=1.2, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.4, shrinkA=0, shrinkB=6),
            zorder=7,
        )

    # Frame & true Bangkok latitude aspect ratio
    mean_lat = float(cam_summary_df["latitude"].mean())
    ax.set_aspect(1.0 / math.cos(math.radians(mean_lat)))
    ax.set_xlim(100.382, 100.648)
    ax.set_ylim(13.686, 13.842)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.grid(True, color="#E2E8F0", linestyle=":", linewidth=0.7)

    # 5 km scale bar (bottom-left)
    deg_5km = 5.0 / (111.32 * math.cos(math.radians(mean_lat)))
    sb_x0, sb_y0 = 100.395, 13.696
    ax.plot([sb_x0, sb_x0 + deg_5km], [sb_y0, sb_y0], color=DARK, lw=3.0, solid_capstyle="butt", zorder=7)
    ax.text(sb_x0 + deg_5km / 2, sb_y0 + 0.0025, "5 km", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=DARK)

    # Colorbar
    cbar = fig.colorbar(sc_handle, ax=ax, fraction=0.032, pad=0.02, extend="both")
    cbar.set_label("Controlled Daytime Δ total_index (clipped to [−0.25, +0.25])", fontsize=10.5, fontweight="bold", color=DARK)
    cbar.ax.tick_params(labelsize=9.8)

    # Legend for Traffy Fondue flood-risk shapes
    legend_handles = [
        Line2D([0], [0], marker=m, color="w", label=lbl, markerfacecolor="#94A3B8", markeredgecolor=ec, markeredgewidth=lw, markersize=8.5)
        for _, m, _, lw, ec, lbl in tier_styles
    ] + [Patch(facecolor="#CBD5E1", edgecolor="none", label="OSM Major Road Network")]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, fontsize=9.3, title="Traffy Fondue Flood Risk", title_fontsize=9.8)

    fig.suptitle(
        "Spatial Pattern of Daytime Rain Impact Across 100 Bangkok CCTV Cameras",
        fontsize=15.0,
        fontweight="bold",
        color=DARK,
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        "Controlled (camera_id, hour, is_weekend) daytime Δ total_index over OSM major roads & Traffy Fondue flood-risk tiers",
        ha="center",
        fontsize=10.5,
        color=MUTED,
    )
    fig.subplots_adjust(top=0.89, bottom=0.09, left=0.08, right=0.90)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    LOGGER.info("Saved Figure 5 -> %s", output_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate 5 publication-ready 300-DPI PNG charts for Bangkok CCTV rain impact analysis."
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=MERGED_ANALYSIS_CSV,
        help=f"Path to merged_hourly.csv (default: {MERGED_ANALYSIS_CSV})",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=TABLES_DIR,
        help=f"Directory containing summary CSVs (default: {TABLES_DIR})",
    )
    parser.add_argument(
        "--osm-roads",
        type=Path,
        default=EXT_OSM_RAW_DIR / "roads.json",
        help=f"Path to cached OSM roads.json (default: {EXT_OSM_RAW_DIR / 'roads.json'})",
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
        default=FIGURES_DIR,
        help=f"Directory to save PNG charts (default: {FIGURES_DIR})",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=FIGURE_DPI,
        help=f"Output PNG resolution in DPI (default: {FIGURE_DPI})",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    ensure_directories()
    configure_plot_style()
    LOGGER.info(
        "Starting figure generation | tables=%s | output=%s | dpi=%d",
        args.tables_dir,
        args.output_dir,
        args.dpi,
    )

    panel_df = pd.read_csv(args.panel)
    day_usable_df = panel_df[
        (panel_df["light"] == PRIMARY_LIGHT)
        & (panel_df["low_coverage"] == 0)
        & (panel_df["total_index"].notna())
    ].copy()

    robustness_df = pd.read_csv(args.tables_dir / "robustness_checks.csv")
    context_all_df = pd.read_csv(args.tables_dir / "context_slicing_daytime.csv")
    context_wk_df = pd.read_csv(args.tables_dir / "context_slicing_weekday.csv")
    cam_summary_df = pd.read_csv(args.tables_dir / "camera_rain_impact_summary.csv")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_simpsons_paradox(
        day_usable_df=day_usable_df,
        robustness_df=robustness_df,
        output_path=args.output_dir / "fig1_simpsons_paradox_weekday_weekend.png",
        dpi=args.dpi,
    )
    plot_fig2_dose_response(
        day_usable_df=day_usable_df,
        robustness_df=robustness_df,
        output_path=args.output_dir / "fig2_rain_intensity_dose_response.png",
        dpi=args.dpi,
    )
    plot_fig3_road_and_context(
        context_all_df=context_all_df,
        context_wk_df=context_wk_df,
        output_path=args.output_dir / "fig3_road_and_context_slicing.png",
        dpi=args.dpi,
    )
    plot_fig4_day_vs_night_glare(
        robustness_df=robustness_df,
        yolo_accuracy_path=args.yolo_accuracy,
        output_path=args.output_dir / "fig4_day_vs_night_glare_bias.png",
        dpi=args.dpi,
    )
    plot_fig5_spatial_map(
        cam_summary_df=cam_summary_df,
        roads_json_path=args.osm_roads,
        output_path=args.output_dir / "fig5_bangkok_spatial_rain_impact_map.png",
        dpi=args.dpi,
    )

    LOGGER.info("All 5 publication-ready figures generated successfully.")


if __name__ == "__main__":
    main()

"""Step 6: data-quality report for slides/README.

Writes <out_dir>/data_quality.md and <out_dir>/coverage_heatmap.png
(valid images per date x hour, all cameras).

Usage: python quality_report.py <detections_clean.csv> <camera_hour.csv> <out_dir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

det_path, hour_path, out = sys.argv[1:4]
d = pd.read_csv(det_path)
h = pd.read_csv(hour_path)
valid = d[d.is_valid == 1]

per_cam = d.groupby("camera_id").is_valid.agg(["size", "mean"])
worst = per_cam.sort_values("mean").head(5)
grid = valid.pivot_table(index="date", columns="hour", values="file", aggfunc="count").fillna(0).astype(int)
expected = d["camera_id"].nunique() * 6
gaps = [(date, hr, int(n)) for date, row in grid.iterrows() for hr, n in row.items()
        if hr < 21 and n < 0.8 * expected]

lines = [
    "# Data quality report", "",
    f"- Images: **{len(d):,}** from **{d.camera_id.nunique()}** cameras, "
    f"{d.date.min()} to {d.date.max()}, {d.hour.min():02d}:00-{d.hour.max():02d}:59",
    f"- Valid images used for analysis: **{len(valid):,}** ({len(valid) / len(d):.1%})",
    "", "## Removed images", "", "| reason | images |", "|---|---|",
    *[f"| {k} | {v:,} |" for k, v in d.loc[d.is_valid == 0, "invalid_reason"].value_counts().items()],
    "", f"- Count outliers flagged (kept): {int(d.count_outlier.sum())}",
    "", "## Coverage", "",
    f"- Valid images per camera: min {valid.groupby('camera_id').size().min()}, "
    f"median {valid.groupby('camera_id').size().median():.0f}, max {valid.groupby('camera_id').size().max()}",
    f"- camera-hour rows: {len(h):,}; low coverage (<3 valid images): {int(h.low_coverage.sum()):,} "
    f"(hour 21 holds only the 21:00 image by design)",
    "- Hours with < 80% of expected images (excluding 21:00):",
    *[f"  - {date} {hr:02d}:00 - {n} of {expected}" for date, hr, n in gaps],
    "", "Cameras with the most invalid images:", "",
    "| camera_id | images | valid share |", "|---|---|---|",
    *[f"| {c} | {int(r['size'])} | {r['mean']:.1%} |" for c, r in worst.iterrows()],
    "", "## Detections (valid images)", "",
    "| light | images | mean vehicles | car | motorcycle | bus | truck |", "|---|---|---|---|---|---|---|",
    *[f"| {k} | {len(g):,} | {g.total.mean():.2f} | {g.car.mean():.2f} | {g.motorcycle.mean():.2f} | "
      f"{g.bus.mean():.2f} | {g.truck.mean():.2f} |" for k, g in valid.groupby("light")],
    "", "## Known limitations", "",
    "- Counts are vehicles visible in one frame every ~10 min, not traffic flow or speed.",
    "- Camera angle and zoom differ, so compare each camera with itself (`total_index`).",
    "- YOLO (COCO) misses small motorcycles and cars with glaring headlights at night; "
    "tuk-tuks may be read as other classes. See the hand-count accuracy check.",
    "- On-screen clocks of some cameras are wrong (e.g. 1970); timestamps come from file names.",
]
with open(os.path.join(out, "data_quality.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

fig, ax = plt.subplots(figsize=(10, 3.6))
im = ax.imshow(grid.values, aspect="auto", cmap="Blues", vmin=0, vmax=expected)
ax.set_xticks(range(len(grid.columns)), [f"{c:02d}" for c in grid.columns])
ax.set_yticks(range(len(grid.index)), [pd.Timestamp(x).strftime("%a %d %b") for x in grid.index])
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        n = grid.values[i, j]
        ax.text(j, i, n, ha="center", va="center", fontsize=7,
                color="white" if n > expected * 0.6 else "black")
ax.set_xlabel("hour of day")
ax.set_title(f"Valid images per hour (all cameras; full hour = {expected})")
fig.colorbar(im, ax=ax, fraction=0.025)
fig.tight_layout()
fig.savefig(os.path.join(out, "coverage_heatmap.png"), dpi=150)
print(f"report -> {out}/data_quality.md, coverage_heatmap.png; gaps: {len(gaps)}")

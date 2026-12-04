"""Step 3: clean the YOLO output and build analysis-ready tables.

Inputs : detections.csv (step 2), cameras.csv (step 1), cctv_images.zip
Outputs: detections_clean.csv  one row per image, with time features and final is_valid
         camera_hour.csv       one row per camera x date x hour (main table for analysis)

Extra checks on top of step 2 (blank / unreadable frames):
- duplicate camera+timestamp            -> keep the first, mark the rest invalid
- frozen frame (same bytes as the previous image of that camera) -> invalid
- timestamp outside the collection window, unknown camera -> invalid
- unusually high counts are only flagged (count_outlier), not removed

Usage: python clean_detections.py <detections.csv> <cameras.csv> <cctv_images.zip> <out_dir>
"""
import os
import sys
import zipfile

import pandas as pd

det_path, cam_path, zip_path, out_dir = sys.argv[1:5]
VEH = ["car", "motorcycle", "bus", "truck"]
WINDOW = (pd.Timestamp("2026-08-25 06:00"), pd.Timestamp("2026-08-31 21:59:59"))
IMAGES_PER_HOUR = 6  # one image every ~10 minutes

d = pd.read_csv(det_path, dtype={"invalid_reason": "string"})
cams = pd.read_csv(cam_path)
n_raw = len(d)
d["timestamp"] = pd.to_datetime(d["timestamp"])
d["invalid_reason"] = d["invalid_reason"].fillna("")

def invalidate(mask, reason):
    m = mask & (d["is_valid"] == 1)
    d.loc[m, "is_valid"] = 0
    d.loc[m, "invalid_reason"] = reason
    return int(m.sum())

# frozen frames: identical bytes to the previous image from the same camera
crc = {i.filename: (i.CRC, i.file_size) for i in zipfile.ZipFile(zip_path).infolist()}
d["crc"] = d["file"].map(lambda f: crc[f][0])
d = d.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
same_as_prev = (d.groupby("camera_id")["crc"].shift() == d["crc"])

removed = {
    "unknown_camera": invalidate(~d["camera_id"].isin(cams["camera_id"]), "unknown_camera"),
    "outside_window": invalidate(~d["timestamp"].between(*WINDOW), "outside_window"),
    "duplicate_timestamp": invalidate(d.duplicated(["camera_id", "timestamp"]), "duplicate_timestamp"),
    "frozen_frame": invalidate(same_as_prev, "frozen_frame"),
}
d = d.drop(columns="crc")

# time features
t = d["timestamp"]
d["date"] = t.dt.date.astype(str)
d["hour"] = t.dt.hour
d["day_name"] = t.dt.day_name()
d["is_weekend"] = (t.dt.day_of_week >= 5).astype(int)
mins = t.dt.hour * 60 + t.dt.minute
# Bangkok, late August: sunrise ~06:00, sunset ~18:35
d["light"] = pd.cut(mins, [-1, 6 * 60 + 29, 18 * 60 + 29, 18 * 60 + 59, 24 * 60],
                    labels=["twilight", "day", "twilight", "night"], ordered=False)

# per-camera outlier flag: total above that camera's 99.5th percentile and >= 2x its median
valid = d["is_valid"] == 1
stats = d[valid].groupby("camera_id")["total"].agg(p995=lambda s: s.quantile(0.995), med="median")
d = d.join(stats, on="camera_id")
d["count_outlier"] = (valid & (d["total"] > d["p995"]) & (d["total"] >= 2 * d["med"].clip(lower=1))).astype(int)
d = d.drop(columns=["p995", "med"])

cols = ["file", "camera_id", "timestamp", "date", "hour", "day_name", "is_weekend", "light",
        "is_valid", "invalid_reason", "width", "height", "brightness", *VEH, "total", "count_outlier"]
d[cols].to_csv(os.path.join(out_dir, "detections_clean.csv"), index=False)

# camera x date x hour
v = d[d["is_valid"] == 1]
g = v.groupby(["camera_id", "date", "hour"])
hourly = g[VEH + ["total"]].mean().round(3).add_prefix("mean_")
hourly["max_total"] = g["total"].max()
hourly["mean_brightness"] = g["brightness"].mean().round(1)
hourly["n_valid"] = g.size()
hourly = hourly.reset_index()
all_imgs = d.groupby(["camera_id", "date", "hour"]).size().rename("n_images").reset_index()
hourly = all_imgs.merge(hourly, how="left", on=["camera_id", "date", "hour"])
hourly["n_valid"] = hourly["n_valid"].fillna(0).astype(int)
hourly["coverage"] = (hourly["n_valid"] / IMAGES_PER_HOUR).clip(upper=1).round(2)
hourly["low_coverage"] = (hourly["n_valid"] < 3).astype(int)
ts = pd.to_datetime(hourly["date"]) + pd.to_timedelta(hourly["hour"], unit="h")
hourly["day_name"] = ts.dt.day_name()
hourly["is_weekend"] = (ts.dt.day_of_week >= 5).astype(int)
hourly["light"] = hourly["hour"].map(lambda h: "day" if 7 <= h <= 17 else ("night" if h >= 19 else "twilight"))
# relative traffic: this hour vs the camera's own typical (median) hourly mean,
# so cameras with different angles/zoom can be compared
ok = hourly["low_coverage"] == 0
base = hourly[ok].groupby("camera_id")["mean_total"].median().rename("camera_median_total")
hourly = hourly.join(base, on="camera_id")
hourly["total_index"] = (hourly["mean_total"] / hourly["camera_median_total"].where(lambda s: s > 0)).round(3)
hourly = hourly.merge(cams[["camera_id", "name_en", "latitude", "longitude"]], on="camera_id", how="left")
hourly.to_csv(os.path.join(out_dir, "camera_hour.csv"), index=False)

print(f"images: {n_raw}, valid: {int(d['is_valid'].sum())}, invalid by reason: "
      f"{d.loc[d['is_valid'] == 0, 'invalid_reason'].value_counts().to_dict()}")
print(f"extra checks removed: {removed}; count outliers flagged: {int(d['count_outlier'].sum())}")
print(f"camera_hour: {len(hourly)} rows, low coverage: {int(hourly['low_coverage'].sum())}")

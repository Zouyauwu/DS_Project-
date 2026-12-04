"""Step 4: pick 90 images for hand counting (checks how accurate YOLO is).

30 day/dry, 30 day/rain, 30 night (15 dry + 15 rain); at most one image per
camera per condition; split evenly between two labellers (A and B).
Images are renamed to neutral ids so labellers don't see YOLO results.

Rain/dry hours come from Open-Meteo hourly precipitation for central Bangkok
(>= 0.5 mm = rain), so a few "rain" images may show dry roads; labellers
record what they see in the `road_wet` column.

Usage: python make_label_set.py <detections_clean.csv> <cctv_images.zip> <labels_dir>
"""
import os
import sys
import zipfile

import pandas as pd

det_path, zip_path, out = sys.argv[1:4]
SEED = 403
CONDITIONS = {  # condition: (n, [(date, hours), ...])
    "day_dry":    (30, [("2026-08-26", range(9, 17)), ("2026-08-25", range(9, 14))]),
    "day_rain":   (30, [("2026-08-29", range(13, 18)), ("2026-08-31", range(12, 18)),
                        ("2026-08-28", range(11, 17))]),
    "night_dry":  (15, [("2026-08-26", [19, 20]), ("2026-08-27", [19, 20])]),
    "night_rain": (15, [("2026-08-31", [19, 20]), ("2026-08-29", [19])]),
}

d = pd.read_csv(det_path)
d = d[d["is_valid"] == 1]
picked = []
used = set()
for cond, (n, windows) in CONDITIONS.items():
    mask = False
    for date, hours in windows:
        mask = mask | ((d["date"] == date) & d["hour"].isin(list(hours)))
    pool = d[mask & ~d["file"].isin(used)].sample(frac=1, random_state=SEED)
    pool = pool.drop_duplicates("camera_id").head(n)
    assert len(pool) == n, f"{cond}: only {len(pool)} images"
    picked.append(pool.assign(condition=cond))
    used.update(pool["file"])
s = pd.concat(picked).sample(frac=1, random_state=SEED).reset_index(drop=True)
s["image_id"] = [f"img_{i + 1:03d}" for i in range(len(s))]
# alternate through the set ordered by condition: same mix for A and B, 45 each
order = s.sort_values(["condition", "image_id"]).index
s.loc[order, "labeller"] = ["A", "B"] * (len(s) // 2) + ["A"] * (len(s) % 2)

z = zipfile.ZipFile(zip_path)
for who in ["A", "B"]:
    os.makedirs(os.path.join(out, "images", who), exist_ok=True)
for r in s.itertuples():
    with open(os.path.join(out, "images", r.labeller, f"{r.image_id}.jpg"), "wb") as f:
        f.write(z.read(r.file))

# key (hidden from labellers): image id -> source file, condition, YOLO counts
s[["image_id", "labeller", "condition", "file", "camera_id", "timestamp",
   "car", "motorcycle", "bus", "truck", "total"]].to_csv(os.path.join(out, "key.csv"), index=False)
# blank sheets for each labeller
for who, part in s.groupby("labeller"):
    sheet = part[["image_id"]].sort_values("image_id").assign(
        car="", motorcycle="", bus="", truck="", road_wet="", notes="")
    sheet.to_csv(os.path.join(out, f"manual_counts_{who}.csv"), index=False)
print(s.groupby(["condition", "labeller"]).size().unstack().to_string())

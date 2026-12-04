"""Compare YOLO models on the test sample: vehicle counts, speed, annotated images.

Usage: python test_yolo.py <sample_dir> <output_dir> <weights_dir>
"""
import os
import sys
import time

import pandas as pd
import torch
from ultralytics import YOLO, settings

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO class ids
RUNS = [("yolo11s", 640), ("yolo11m", 640), ("yolo11m", 960)]
CONF = 0.25

sample_dir, out_dir, weights_dir = sys.argv[1:4]
settings.update({"sync": False})  # no usage analytics
device = "mps" if torch.backends.mps.is_available() else "cpu"
files = sorted(os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.endswith(".jpg"))
os.makedirs(out_dir, exist_ok=True)

rows = []
for name, size in RUNS:
    model = YOLO(os.path.join(weights_dir, f"{name}.pt"))
    args = dict(imgsz=size, conf=CONF, classes=list(VEHICLES), device=device, verbose=False)
    model.predict(files[0], **args)  # warm-up, not timed
    start = time.perf_counter()
    results = [model.predict(f, **args)[0] for f in files]
    seconds = (time.perf_counter() - start) / len(files)
    tag = f"{name}_{size}"
    for path, result in zip(files, results):
        file = os.path.basename(path)
        classes = [int(c) for c in result.boxes.cls.tolist()]
        row = {"run": tag, "file": file, "condition": "_".join(file.split("_")[:2])}
        row.update({label: classes.count(i) for i, label in VEHICLES.items()})
        row["total"] = len(classes)
        row["sec_per_image"] = seconds
        rows.append(row)
    # annotated copies of a few images per condition, for checking by eye
    shown = {}
    for path, result in zip(files, results):
        cond = "_".join(os.path.basename(path).split("_")[:2])
        if shown.get(cond, 0) < 3:
            result.save(os.path.join(out_dir, f"{tag}__{os.path.basename(path)}"))
            shown[cond] = shown.get(cond, 0) + 1
    print(f"{tag}: {seconds * 1000:.0f} ms/image on {device}, full set (61,319) ~ {seconds * 61319 / 60:.0f} min")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(out_dir, "test_counts.csv"), index=False)
print("\nmean vehicles per image")
print(df.groupby(["run", "condition"])[[*VEHICLES.values(), "total"]].mean().round(2).to_string())

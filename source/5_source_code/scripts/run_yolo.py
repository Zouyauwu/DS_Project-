"""Run YOLO vehicle detection on every image in the CCTV zip -> detections.csv.

Reads images straight from the zip (no extraction), flags blank/broken frames,
and appends results in batches so an interrupted run resumes where it stopped.

Usage: python run_yolo.py <cctv_images.zip> <weights.pt> <detections.csv> [--limit N]
"""
import argparse
import csv
import io
import os
import re
import time
import zipfile

import torch
from PIL import Image, ImageStat
from ultralytics import YOLO, settings

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO class ids
NAME_RE = re.compile(r"/(\d+)/[^/]*_(\d{8})_(\d{6})\.jpg$")
FIELDS = ["file", "camera_id", "timestamp", "is_valid", "invalid_reason",
          "width", "height", "brightness", *VEHICLES.values(), "total"]

p = argparse.ArgumentParser()
p.add_argument("zip"); p.add_argument("weights"); p.add_argument("out")
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--conf", type=float, default=0.25)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--limit", type=int, default=0)
a = p.parse_args()

settings.update({"sync": False})
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = YOLO(a.weights)
z = zipfile.ZipFile(a.zip)
items = sorted((i for i in z.infolist() if not i.is_dir()), key=lambda i: i.filename)
if a.limit:
    items = items[:a.limit]

done = set()
if os.path.exists(a.out):
    with open(a.out, newline="", encoding="utf-8") as f:
        done = {r["file"] for r in csv.DictReader(f)}
todo = [i for i in items if i.filename not in done]
print(f"{len(items)} images, {len(done)} already done, {len(todo)} to run on {device}", flush=True)

new_file = not os.path.exists(a.out)
out = open(a.out, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(out, fieldnames=FIELDS)
if new_file:
    writer.writeheader()

start = time.perf_counter()
for b in range(0, len(todo), a.batch):
    batch_rows, images, img_rows = [], [], []
    for info in todo[b:b + a.batch]:
        m = NAME_RE.search(info.filename)
        row = dict.fromkeys(FIELDS, "")
        row.update(file=info.filename, is_valid=0)
        if m:
            row["camera_id"] = m[1]
            ts = m[2] + m[3]
            row["timestamp"] = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[8:10]}:{ts[10:12]}:{ts[12:14]}"
        try:
            img = Image.open(io.BytesIO(z.read(info))).convert("RGB")
            gray = ImageStat.Stat(img.convert("L"))
            row.update(width=img.width, height=img.height, brightness=round(gray.mean[0], 1))
            if not m:
                row["invalid_reason"] = "bad_filename"
            elif gray.stddev[0] < 5:
                row["invalid_reason"] = "blank_frame"
            else:
                row["is_valid"] = 1
                images.append(img); img_rows.append(row)
        except Exception as e:  # corrupt / unreadable JPEG
            row["invalid_reason"] = f"unreadable:{type(e).__name__}"
        batch_rows.append(row)

    if images:
        results = model.predict(images, imgsz=a.imgsz, conf=a.conf, classes=list(VEHICLES),
                                agnostic_nms=True, device=device, verbose=False)
        for row, r in zip(img_rows, results):
            cls = [int(c) for c in r.boxes.cls.tolist()]
            for i, label in VEHICLES.items():
                row[label] = cls.count(i)
            row["total"] = len(cls)

    writer.writerows(batch_rows)
    out.flush()
    n = b + len(batch_rows)
    if n % (a.batch * 50) < a.batch or n == len(todo):
        rate = n / (time.perf_counter() - start)
        print(f"{n}/{len(todo)}  {rate:.1f} img/s  ~{(len(todo) - n) / rate / 60:.0f} min left", flush=True)

out.close()
print("done", flush=True)

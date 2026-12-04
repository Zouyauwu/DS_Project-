"""Step 5 (after hand counting): compare hand counts with YOLO.

Reads labels/key.csv and the filled-in labels/manual_counts_A.csv / _B.csv.
Writes outputs/yolo_accuracy.csv and prints, per condition and vehicle type:
  - recall-like ratio  = YOLO total / hand total  (below 1 = YOLO misses vehicles)
  - MAE                = mean absolute error per image
  - bias               = mean (YOLO - hand) per image

Usage: python evaluate_labels.py <labels_dir> <output_csv>
"""
import os
import sys

import pandas as pd

labels, out = sys.argv[1:3]
VEH = ["car", "motorcycle", "bus", "truck"]
key = pd.read_csv(os.path.join(labels, "key.csv"))
sheets = []
for who in ["A", "B"]:
    path = os.path.join(labels, f"manual_counts_{who}.csv")
    m = pd.read_csv(path)
    filled = m[VEH].notna().all(axis=1)
    if not filled.all():
        print(f"{who}: {int((~filled).sum())} rows not filled yet - skipped")
    sheets.append(m[filled])
hand = pd.concat(sheets)
if hand.empty:
    print("no hand counts yet - fill labels/manual_counts_A.csv and _B.csv first")
    sys.exit(0)
hand["total"] = hand[VEH].sum(axis=1)
m = key.merge(hand, on="image_id", suffixes=("_yolo", "_hand"))

rows = []
for cond, g in [*m.groupby("condition"), ("all", m)]:
    for v in [*VEH, "total"]:
        y, h = g[f"{v}_yolo"], g[f"{v}_hand"]
        rows.append({"condition": cond, "vehicle": v, "images": len(g),
                     "hand_sum": int(h.sum()), "yolo_sum": int(y.sum()),
                     "yolo_to_hand": round(y.sum() / h.sum(), 2) if h.sum() else None,
                     "mae": round((y - h).abs().mean(), 2), "bias": round((y - h).mean(), 2)})
r = pd.DataFrame(rows)
r.to_csv(out, index=False)
print(r[r.vehicle == "total"].to_string(index=False))
print("\nby vehicle (all conditions)")
print(r[r.condition == "all"].to_string(index=False))

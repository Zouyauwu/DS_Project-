# Bangkok CCTV Image Analysis — Data Engineering

2110403 DSDE-CEDT project, 2026/1. This part turns 61,319 raw CCTV images from
100 BMA cameras (25–31 Aug 2026, 06:00–21:00) into clean tables for the Data
Science and Dashboard parts.

![pipeline](outputs/pipeline_diagram.svg)

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# put the course files in data/zip/cctv_images.zip and data/info/cctv_info.csv
# put YOLO weights in weights/yolo11m.pt
.venv/bin/python pipeline.py            # runs only steps that are out of date
.venv/bin/python pipeline.py --list     # status of each step
.venv/bin/python pipeline.py --force    # rerun everything
```

Full run on an Apple M3 (MPS): about 1 hour, almost all of it YOLO. Step 2
saves results as it goes and resumes after an interruption.

## Steps

| # | Step | What it does | Output |
|---|---|---|---|
| 1 | `clean_cameras` | drops `ip_address`; fixes 6 missing/placeholder English names ("connect BMAcctv"); splits traffic codes (e.g. `TF-KS-01`) out of Thai names; checks unique ids, Bangkok coordinates, image count per camera | `cameras.csv` |
| 2 | `detect_vehicles` | reads images straight from the zip; marks blank frames (grey placeholder, pixel std < 5) and unreadable files; YOLO11m (COCO, 640 px, conf 0.25, class-agnostic NMS) counts car / motorcycle / bus / truck | `detections.csv` |
| 3 | `clean_detections` | removes duplicate timestamps, frozen frames (same bytes as previous image), out-of-window times; adds date, hour, weekday, weekend, day/twilight/night; flags count outliers; builds the hourly table | `detections_clean.csv`, `camera_hour.csv` |
| 4 | `make_label_set` | 90 images (30 day-dry, 30 day-rain, 30 night) split between two people for hand counting | `labels/` |
| 5 | `evaluate_labels` | compares hand counts with YOLO per condition and vehicle type (runs once the sheets are filled) | `outputs/yolo_accuracy.csv` |
| 6 | `quality_report` | summary of removed images, coverage gaps, counts by light | `outputs/data_quality.md`, `outputs/coverage_heatmap.png` |

## Output tables (`data/processed/`)

**`cameras.csv`** — one row per camera
`camera_id, traffic_code, name_th, detail_th, name_en, detail_en, name_en_source, latitude, longitude, image_count, images_in_zip`

**`detections_clean.csv`** — one row per image
`file, camera_id, timestamp, date, hour, day_name, is_weekend, light, is_valid, invalid_reason, width, height, brightness, car, motorcycle, bus, truck, total, count_outlier`
Use only rows with `is_valid = 1`.

**`camera_hour.csv`** — one row per camera × date × hour (main table for analysis)
`camera_id, date, hour, n_images, mean_car, mean_motorcycle, mean_bus, mean_truck, mean_total, max_total, mean_brightness, n_valid, coverage, low_coverage, day_name, is_weekend, light, camera_median_total, total_index, name_en, latitude, longitude`

- `total_index` = `mean_total` ÷ the camera's own median hourly `mean_total`.
  1.0 = normal for that camera, 1.5 = 50 % more vehicles than usual. Use it to
  compare cameras, because each camera has a different angle and zoom.
- Drop rows with `low_coverage = 1` (fewer than 3 valid images that hour).
  Hour 21 only holds the 21:00 image, so it is always low coverage.
- To join weather: match on `date` + `hour` (and the camera's nearest grid point
  if weather is per location).

## Known limitations

- A count is the vehicles visible in one frame every ~10 minutes, not flow or speed.
- YOLO trained on COCO misses small or distant motorcycles and cars with glaring
  headlights at night, and has no tuk-tuk class. See the hand-count check before
  drawing conclusions about night or vehicle mix.
- Some cameras show a wrong on-screen clock (e.g. 1970); timestamps come from the file names.
- Thai names in the source are cut at a fixed length; use `name_en` for labels.

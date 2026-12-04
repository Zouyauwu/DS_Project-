# Data quality report

- Images: **61,319** from **100** cameras, 2026-08-25 to 2026-08-31, 06:00-21:59
- Valid images used for analysis: **60,815** (99.2%)

## Removed images

| reason | images |
|---|---|
| blank_frame | 504 |

- Count outliers flagged (kept): 254

## Coverage

- Valid images per camera: min 600, median 608, max 627
- camera-hour rows: 10,728; low coverage (<3 valid images): 519 (hour 21 holds only the 21:00 image by design)
- Hours with < 80% of expected images (excluding 21:00):
  - 2026-08-26 07:00 - 479 of 600
  - 2026-08-27 06:00 - 18 of 600
  - 2026-08-27 07:00 - 16 of 600
  - 2026-08-27 08:00 - 114 of 600

Cameras with the most invalid images:

| camera_id | images | valid share |
|---|---|---|
| 603 | 612 | 98.4% |
| 939 | 613 | 98.4% |
| 11 | 612 | 98.5% |
| 913 | 610 | 98.7% |
| 915 | 613 | 98.7% |

## Detections (valid images)

| light | images | mean vehicles | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| day | 48,261 | 7.03 | 5.20 | 0.75 | 0.27 | 0.81 |
| night | 8,731 | 3.63 | 3.13 | 0.18 | 0.16 | 0.15 |
| twilight | 3,823 | 4.59 | 3.74 | 0.33 | 0.20 | 0.31 |

## Known limitations

- Counts are vehicles visible in one frame every ~10 min, not traffic flow or speed.
- Camera angle and zoom differ, so compare each camera with itself (`total_index`).
- YOLO (COCO) misses small motorcycles and cars with glaring headlights at night; tuk-tuks may be read as other classes. See the hand-count accuracy check.
- On-screen clocks of some cameras are wrong (e.g. 1970); timestamps come from file names.

# Bangkok CCTV Image Analysis — Tech 2 (External Data Collection & Rain Impact Analysis)

**Course:** 2110403 DSDE-CEDT (2026/1)  
**Research Question:** *How do different types of Bangkok roads respond to rain?* (ถนนกรุงเทพแต่ละแบบรับมือฝนต่างกันอย่างไร)  
**Base Dataset:** 100 Bangkok BMA CCTV cameras (~61,319 images; 60,815 valid) from **25–31 Aug 2026** (`Asia/Bangkok`, UTC+7).

---

## Project Structure

```text
.
├── data/
│   ├── raw/            # Input files from Tech 1 (camera_hour.csv, cameras.csv, detections_clean.csv)
│   ├── external/       # Raw & cleaned outputs from the 3 external sources
│   └── processed/      # Merged analysis-ready datasets & exports for Tech 3 Dashboard
├── src/
│   ├── config.py       # Shared constants (date range, timezone, paths, rain thresholds, schema)
│   ├── scraping/       # 3 separated external data collection scripts
│   │   ├── fetch_open_meteo.py   # Source 1: Open-Meteo Historical Weather API
│   │   ├── fetch_osm_poi.py      # Source 2: OpenStreetMap (Overpass API / OSMnx) POIs & roads
│   │   └── fetch_source3.py      # Source 3: Traffy Fondue / Air4Thai / BMA Flood-Prone Spots
│   └── analysis/
│       ├── merge_datasets.py     # Join Tech 1 + 3 external sources & export Tech 3 CSVs
│       ├── analyze_rain_impact.py# Within-camera, within-hour rain impact & statistical tests
│       └── plot_figures.py       # High-res (300 DPI) publication-ready charts for slides
├── outputs/
│   ├── figures/        # High-res PNG charts for presentation slides
│   └── tables/         # Summary CSVs for key insights
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Input Data Schema (`data/raw/`)

Populated from Tech 1 (`source/1_analysis_data_tech2_tech3/data/processed/`):

| File | Rows × Cols | Key Columns | Notes |
|---|---:|---|---|
| `cameras.csv` | 100 × 11 | `camera_id`, `name_th`, `name_en`, `latitude`, `longitude`, `image_count` | `ip_address` already removed; lat `13.698–13.824`, lon `100.395–100.630` |
| `camera_hour.csv` | 10,728 × 22 | `camera_id`, `date`, `hour`, `mean_car`, `mean_motorcycle`, `mean_bus`, `mean_truck`, `mean_total`, `total_index`, `low_coverage`, `is_weekend`, `light` | Dates `2026-08-25`..`2026-08-31`, hours `6..21`; `day` = 07–17, `twilight` = 06 & 18, `night` = 19–21; filter `low_coverage == 0` (10,209 rows) |
| `detections_clean.csv` | 61,319 × 19 | `camera_id`, `timestamp`, `is_valid`, `car`, `motorcycle`, `bus`, `truck`, `total` | Per-image table (optional for drill-down checks) |

**Optional future hooks (place in `data/raw/` when ready):**
- `camera_clusters.csv` (from Tech 3) — merged on `camera_id` to slice rain impact by traffic-profile cluster.
- `yolo_accuracy.csv` (from Tech 1 `evaluate_labels.py`) — used to attach YOLO detection-accuracy caveats (e.g., daytime vs. nighttime / rain recall).

---

## Setup

Using the `dsde` Conda environment or a virtual environment:

```bash
# Option A: Conda
conda activate dsde
pip install -r requirements.txt

# Option B: venv
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## How to Run (In Order)

Run all scripts as modules from the project root so `src.config` resolves cleanly:

### 1. External Data Collection (`src/scraping/`)
```bash
# Source 1: Open-Meteo Historical Weather API (25–31 Aug 2026, Asia/Bangkok)
python -m src.scraping.fetch_open_meteo

# Source 2: OpenStreetMap POIs & road context (Overpass API / OSMnx)
python -m src.scraping.fetch_osm_poi

# Source 3: Traffy Fondue (or --provider air4thai / bma_flood)
python -m src.scraping.fetch_source3 --provider traffy
```

### 2. Data Integration & Dashboard Exports (`src/analysis/merge_datasets.py`)
```bash
python -m src.analysis.merge_datasets
```
Exports clean **UTF-8-SIG** CSVs (with `ip_address` guaranteed absent) to `data/processed/`:
- `weather_hour.csv` — hourly weather per camera (`camera_id`, `date`, `hour`, `timestamp`, `rain_mm`, `is_rain`, ...; directly compatible with Tech 3's `app.py` when used as `weather.csv`, using `RAIN_THRESHOLD_MM = 0.5`).
- `camera_poi.csv` — OSM road class & nearby POI counts per camera.
- `camera_external.csv` — Source 3 risk/external metrics linked to each camera.
- `analysis_panel.csv` — merged camera × date × hour analysis table.

### 3. Rain Impact Analysis & Visualization
```bash
# Controlled within-camera, within-hour analysis (daytime primary, night secondary)
python -m src.analysis.analyze_rain_impact

# Generate 300-DPI PNG charts in outputs/figures/
python -m src.analysis.plot_figures
```

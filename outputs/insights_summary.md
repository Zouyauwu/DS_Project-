# Rain Impact Analysis — Key Insights & Presentation Summary

**Research Question:** *How do different types of Bangkok roads respond to rain?* (ถนนกรุงเทพแต่ละแบบรับมือฝนต่างกันอย่างไร)  
**Dataset:** 100 BMA CCTV cameras (`60,815` valid images; `7,506` usable daytime camera-hours from **25–31 Aug 2026**, `Asia/Bangkok`) integrated with **3 independent external sources** — Open-Meteo Historical Weather API, OpenStreetMap (Overpass API), and Traffy Fondue Public GeoJSON API.  
**Primary Method:** Controlled paired comparison within the exact same **`(camera_id, hour, is_weekend)`** during **daytime (`07:00–17:00`)** at `rain_mm >= 0.5 mm/hr` (`1,216` matched pairs across all `100` cameras), using unbiased ratio-of-means `% change` and camera-level independent nonparametric tests.

---

## Executive Answer
- **EN:** Bangkok daytime traffic does **not** simply vanish in rain. Once weekday/weekend confounding is controlled, light-to-moderate rain causes a slight **buildup of visible vehicles (`+2.05%`)** driven by weekend congestion (`+5.50%`), while **heavy weekday rain (`>= 1.0 mm/hr`) suppresses trips (`-3.03%`)**. Crucially, **where you drive matters**: secondary arterials and mall corridors build up traffic, whereas collector/local roads and chronically flood-prone corridors see car/motorcycle drops.
- **TH:** ปริมาณรถในกรุงเทพช่วงกลางวันไม่ได้หายไปทันทีเมื่อฝนตก — หลังควบคุมตัวแปรวันธรรมดา/วันหยุด พบว่าฝนตกปรอยๆ ถึงปานกลางทำให้จำนวนรถที่ค้างในเฟรมกล้อง **เพิ่มขึ้นเล็กน้อย (`+2.05%`)** โดยเฉพาะช่วงวันหยุด (`+5.50%`) แต่เมื่อฝนตกหนักในวันธรรมดา (`>= 1.0 mm/hr`) ปริมาณรถจึงเริ่ม **ลดลงอย่างมีนัยสำคัญ (`-3.03%`)** ทั้งนี้ถนนแต่ละแบบตอบสนองต่างกัน: ถนนสายรองและโซนใกล้ห้างมีรถสะสมเพิ่มขึ้น ขณะที่ถนนสายย่อยและพื้นที่เสี่ยงน้ำท่วมซ้ำซากมีปริมาณรถลดลง

---

## 5 Headline Insights (Linked to Slide Figures)

### 1. Simpson's Paradox: Controlling for Day-Type Reverses the Naive Result
*Figure:* `outputs/figures/fig1_simpsons_paradox_weekday_weekend.png`
- **EN:** Naive `(camera_id, hour)` pairing shows a spurious **`-2.75%`** drop (`p = 3.5e-5`, `n = 986` pairs) because weekends have lower baseline volume (`dry mean = 0.952` vs. weekday `1.182`) **and** rained more (`43.6%` vs. `36.6%`). Controlling for `(camera_id, hour, is_weekend)` flips the sign to **`+2.05%`** (`p = 0.0185`, `n = 1,216` pairs): **Weekday** rain at `>= 0.5 mm/hr` is flat (`+0.82%`, `p = 0.96`), while **Weekend** rain surges **`+5.50%`** (`p = 0.00017`, cars `+4.32%`, buses `+21.6%`, trucks `+23.6%`).
- **TH:** หากจับคู่แค่ `(กล้อง, ชั่วโมง)` โดยไม่แยกวันธรรมดา/วันหยุด จะเกิด **Simpson's Paradox** ทำให้เห็นว่ารถลดลง `-2.75%` ทั้งที่ความจริงเป็นเพราะวันหยุดรถน้อยกว่า (`-19%`) แต่ดันมีสัดส่วนชั่วโมงฝนตกสูงกว่า (`43.6%` เทียบ `36.6%`) เมื่อควบคุม `(กล้อง, ชั่วโมง, วันธรรมดา/วันหยุด)` ผลกลับทิศเป็น **`+2.05%`** (`p = 0.0185`) โดยวันธรรมดาคงที่ (`+0.82%`) แต่วันหยุดรถสะสมพุ่ง **`+5.50%`** (`p = 0.00017`)

### 2. Rain Intensity Threshold: Slowdown in Light Rain vs. Suppression in Heavy Weekday Rain
*Figure:* `outputs/figures/fig2_rain_intensity_dose_response.png`
- **EN:** Under controlled pairing, light rain (`>= 0.1 mm/hr`: `+5.24%`, `>= 0.5 mm/hr`: `+2.05%`) keeps vehicles in frame longer due to wet-road slowdown. On **weekdays**, once rainfall crosses **`>= 1.0 mm/hr`**, the effect flips to statistically significant trip suppression (**`-3.03%`**, `p = 0.0047`, `n = 682` pairs; `>= 2.0 mm/hr`: `-2.40%`, `p = 0.052`).
- **TH:** ระดับความแรงของฝนมีจุดเปลี่ยนชัดเจน — ฝนเบาทำให้รถชะลอตัวค้างในเฟรมมากขึ้น (`+2.05%` ถึง `+5.24%`) แต่ในวันธรรมดา เมื่อฝนตกหนักตั้งแต่ **`>= 1.0 mm/hr`** ขึ้นไป ปริมาณรถพลิกเป็น **ลดลงอย่างมีนัยสำคัญ `-3.03%`** (`p = 0.0047`)

### 3. Road Class, Chronic Flood Risk & Mall Proximity Drive Divergent Responses
*Figure:* `outputs/figures/fig3_road_and_context_slicing.png`
- **EN:**
  - **Road Class (OSM):** Motorcycle response differs significantly across road classes (**Kruskal-Wallis `p = 0.034`**): Secondary Arterials (`n = 43`) build up (`+2.72%` total `p = 0.045`; `+6.82%` motorcycles `p = 0.013`), while Collector/Local roads (`n = 11`) dip (`-3.61%` total, `-8.85%` motorcycles).
  - **Flood Risk (Traffy Fondue):** Low (`+2.12%`) and Medium (`+3.64%`, `p = 0.029`; cars `+3.23%`, `p = 0.034`) flood-risk areas experience rain congestion buildup, whereas **High flood-risk corridors** (`n = 33`, `>31` season flood reports within 1 km) see **no buildup and a car dip (`-2.15%` all-day, `-2.68%` weekday; KW `p = 0.082`)** — consistent with drivers avoiding flood-prone routes.
  - **Mall Proximity (Weekday Cars):** Significant divergence (**Mann-Whitney `p = 0.048`**): non-mall roads (`n = 45`) lose cars (`-1.98%`, `p = 0.045`), while mall-adjacent corridors (`n = 55`) hold positive (`+0.44%` weekday; `+2.03%` all-daytime `p = 0.048`).
- **TH:**
  - **ประเภทถนน (OSM):** การเปลี่ยนแปลงของมอเตอร์ไซค์แตกต่างกันอย่างมีนัยสำคัญ (`Kruskal-Wallis p = 0.034`) — ถนนสายรองมีรถสะสมเพิ่ม (`+2.72%`, มอเตอร์ไซค์ `+6.82%`) ขณะที่ถนนสายย่อยลดลง (`-3.61%`, มอเตอร์ไซค์ `-8.85%`)
  - **พื้นที่เสี่ยงน้ำท่วม (Traffy Fondue):** โซนเสี่ยงต่ำ/ปานกลางมีรถติดสะสมเพิ่มขึ้น (`+2.1%` ถึง `+3.6%`) แต่ **โซนเสี่ยงน้ำท่วมสูง (`>31` เรื่อง/1 กม.)** กลับมีปริมาณรถยนต์ลดลง (`-2.15%` ภาพรวม, `-2.68%` วันธรรมดา) สะท้อนพฤติกรรมเลี่ยงเส้นทางน้ำท่วม
  - **โซนห้างสรรพสินค้า (วันธรรมดา):** รถยนต์ในพื้นที่ใกล้ห้าง (`<= 300 ม.`) คงตัว/เพิ่ม (`+0.44%`) ต่างจากถนนที่ไม่มีห้างซึ่งลดลง `-1.98%` อย่างมีนัยสำคัญ (`Mann-Whitney p = 0.048`)

### 4. Why Daytime Must Be Primary: Nighttime Glare Triggers a Severe Detection Collapse
*Figure:* `outputs/figures/fig4_day_vs_night_glare_bias.png`
- **EN:** Even under strict `(camera_id, hour, is_weekend)` control, **Nighttime (`19:00–21:00`)** shows a massive apparent drop (**`-16.69%`** total, **`-17.35%`** cars, **`-38.74%`** motorcycles, `p = 1.5e-9`) alongside a sharp brightness drop (`-0.87` vs. daytime `-0.13`). Wet-road reflections, headlight glare, and rain streaks severely degrade YOLO detection at night, validating daytime (`07:00–17:00`) as the primary analysis.
- **TH:** แม้ควบคุมตัวแปรครบแล้ว ช่วง **กลางคืน (`19:00–21:00`)** ยังเห็นยอดตรวจจับร่วงผิดปกติถึง **`-16.69%`** (มอเตอร์ไซค์ร่วง **`-38.74%`**, `p = 1.5e-9`) ร่วมกับค่าความสว่างภาพที่ลดลง (`-0.87`) ยืนยันผลกระทบจากแสงไฟหน้ารถสะท้อนพื้นถนนเปียกและความมืดต่อโมเดล YOLO จึงจำเป็นต้องใช้ช่วงกลางวันเป็นผลวิเคราะห์หลัก

### 5. Spatial Pattern & Outlier Transparency Across 100 Cameras
*Figure:* `outputs/figures/fig5_bangkok_spatial_rain_impact_map.png`
- **EN:** Mapping all 100 cameras over Bangkok's OSM road network reveals spatially heterogeneous rain responses: historic Phra Nakhon high-flood-risk corridors (e.g., Cam `395` *Sao Chingcha*, `Δ = -0.23`) tend to drop, while outer/commercial arterials show congestion buildup.
- **TH:** แผนที่เชิงพื้นที่ของกล้องทั้ง 100 ตัวบนโครงข่ายถนนกรุงเทพแสดงให้เห็นความต่างตามพื้นที่อย่างชัดเจน โดยย่านเมืองเก่าเสี่ยงน้ำท่วมสูง (เช่น กล้อง `395` แยกเสาชิงช้า) มีแนวโน้มรถลดลง ขณะที่ถนนสายหลัก/ย่านการค้าหลายจุดเกิดการสะสมตัวของรถ

---

## Methodological Caveats (For Slides & Q&A)

1. **Spatial Weather Resolution (Open-Meteo):** The 100 cameras snap to **9 unique ERA5/Open-Meteo grid cells** (~9–11 km resolution; max 39 cameras in central Bangkok cell `(13.74341, 100.49586)`). Hyper-local cloudbursts smaller than ~10 km cannot be separated within the same grid cell.
2. **Traffy Fondue 2026 API Tagging Caveat:** Traffy stopped populating `problem_type_abdul` after Nov 2025 on 2026 tickets. We resolved this using the API's `text=` full-text filter (`น้ำท่วม` ∪ `น้ำขัง`, `3,912` unique tickets in Jun–Aug 2026 BKK, zero future leakage past Aug 31).
3. **Outlier & Metadata Anomalies Handled Explicitly:**
   - **Camera `939` (*Mahatthai Intersection*):** Small-denominator artifact (`camera_median_total ≈ 0.33` veh/frame → `+0.6` cars inflates `total_index` by `+1.03`). Excluding Cam `939` (`n = 99`) preserves the controlled daytime finding (`+1.11%`, `p = 0.036`).
   - **Camera `1188`:** Metadata mismatch (`name_en` says *Ratchathewi Intersection*, while coordinates sit on an outer western Bangkok trunk road). Excluding Cam `1188` (`n = 99`) leaves results unchanged (`+1.99%`, `p = 0.025`).
4. **CCTV Frame Counts vs. Traffic Flow & YOLO Recall:** YOLO counts visible vehicles per snapshot (~every 10 min), not speed or throughput — slower congested traffic can increase visible counts per frame. Zero-inflation in `mean_motorcycle` (`28%` of pairs have `dry == 0`) was handled via unbiased ratio-of-means `% change`. Manual hand-count accuracy (`yolo_accuracy.csv` from Tech 1 `evaluate_labels.py`) is hooked into `analyze_rain_impact.py` and `plot_figures.py` and will auto-annotate once filled.

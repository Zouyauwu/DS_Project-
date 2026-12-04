"""Bangkok CCTV dashboard
ติดตั้ง: pip install streamlit pandas numpy scikit-learn "plotly>=5.24"  (ใช้ streamlit รุ่นล่าสุด)
รัน:    streamlit run app.py

ไฟล์ข้อมูลจริง (วางไว้โฟลเดอร์เดียวกัน)
  camera_hour.csv, cameras.csv : จากขั้น Data Engineering
  weather.csv (ยังไม่บังคับ)   : timestamp หรือ date + hour, rain_mm, camera_id (ถ้ามี)
หาไฟล์ข้าง app.py หรือใน data/processed ถ้าไม่พบจะใช้ข้อมูลจำลอง
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans

HERE = Path(__file__).parent
VEHICLES = ["car", "motorcycle", "bus", "truck"]
RAIN_MM = 0.5
TYPE_TH = {"car": "รถยนต์", "motorcycle": "มอเตอร์ไซค์", "bus": "รถบัส", "truck": "รถบรรทุก"}
CLUSTER_COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]
WEATHER_COLORS = {"ฝนตก": "#2a78d6", "ไม่ตก": "#eb6834", "ไม่มีข้อมูล": "#8a8984"}


def mock_data():
    rng = np.random.default_rng(42)
    cameras = pd.DataFrame({
        "camera_id": range(1, 101),
        "location": [f"กล้องจำลอง {i}" for i in range(1, 101)],
        "latitude": rng.uniform(13.70, 13.82, 100),
        "longitude": rng.uniform(100.47, 100.58, 100),
    })
    hours = pd.date_range("2026-08-25", periods=7 * 24, freq="h")
    weather = pd.MultiIndex.from_product(
        [cameras.camera_id, hours], names=["camera_id", "timestamp"]
    ).to_frame(index=False)
    rain_by_hour = pd.Series(np.where(rng.random(len(hours)) < 0.12, 2.0, 0.0), index=hours)
    weather["rain_mm"] = weather.timestamp.map(rain_by_hour)

    det = weather[["camera_id", "timestamp"]].copy()
    h = det.timestamp.dt.hour
    peak = np.where(det.camera_id % 2 == 0, 8, 18)  # สร้างรูปแบบเช้า/เย็น
    level = 3 + 12 * np.exp(-((h - peak) ** 2) / 8)
    for name, share in zip(VEHICLES, [0.55, 0.35, 0.04, 0.06]):
        det[name] = rng.poisson(level * share)
    return det, weather, cameras


def find(name):
    for folder in (HERE, HERE / "data" / "processed"):
        if (folder / name).exists():
            return folder / name
    return None


@st.cache_data
def load_data():
    hourly_path, cam_path = find("camera_hour.csv"), find("cameras.csv")
    if not (hourly_path and cam_path):
        det, weather, cameras = mock_data()
        return det.assign(n=1), weather, cameras, True

    h = pd.read_csv(hourly_path)
    h = h[h.low_coverage == 0]  # ตัดชั่วโมงที่มีภาพใช้ได้น้อยกว่า 3 ภาพ
    det = h[["camera_id"]].copy()
    det["timestamp"] = pd.to_datetime(h.date) + pd.to_timedelta(h.hour, unit="h")
    for v in VEHICLES:
        det[v] = h[f"mean_{v}"]
    det["n"] = h.n_valid

    cameras = pd.read_csv(cam_path)
    cameras["location"] = cameras.name_en.fillna(cameras.name_th)

    # weather.csv: timestamp (หรือ date + hour), rain_mm และ camera_id ถ้ามี
    weather = None
    if find("weather.csv"):
        weather = pd.read_csv(find("weather.csv"))
        if "timestamp" not in weather:
            weather["timestamp"] = pd.to_datetime(weather.date) + pd.to_timedelta(weather.hour, unit="h")
        weather["timestamp"] = pd.to_datetime(weather.timestamp)
    return det, weather, cameras, False


def prepare(det, weather):
    det = det.copy()
    det["hour"] = det.timestamp.dt.hour
    det["day_type"] = np.where(det.timestamp.dt.dayofweek >= 5, "วันหยุดสุดสัปดาห์", "วันธรรมดา")
    if weather is None:
        det["rain_mm"] = np.nan
    else:
        keys = [c for c in ("camera_id",) if c in weather] + ["time_hour"]
        w = weather.assign(time_hour=weather.timestamp.dt.floor("h"))
        w = w.groupby(keys, as_index=False).rain_mm.max()
        det["time_hour"] = det.timestamp.dt.floor("h")
        det = det.merge(w, on=keys, how="left")
    det["weather"] = np.select(
        [det.rain_mm.isna(), det.rain_mm >= RAIN_MM], ["ไม่มีข้อมูล", "ฝนตก"], "ไม่ตก"
    )
    return det


def cluster_cameras(det, k):
    """จัดกลุ่มตามรูปทรงรายชั่วโมง (หารด้วยค่าเฉลี่ยของกล้องตัวเอง)"""
    total = det.assign(total=det[VEHICLES].sum(axis=1))
    profile = total.pivot_table(index="camera_id", columns="hour", values="total")
    profile = profile.div(profile.mean(axis=1).replace(0, np.nan), axis=0)
    profile = profile.dropna(how="all")
    filled = profile.fillna(profile.mean()).fillna(0)
    k = min(k, len(filled))
    raw = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(filled)
    # เรียงเลขกลุ่มตามชั่วโมงที่รถมากสุด เพื่อให้ชื่อและสีอ่านง่าย
    means = filled.groupby(raw).mean()
    order = means.idxmax(axis=1).sort_values(kind="stable")
    names = {old: f"กลุ่ม {i} (สูงสุด {peak:02d} น.)" for i, (old, peak) in enumerate(order.items(), 1)}
    labels = pd.Series(raw, index=filled.index, name="cluster").map(names)
    return labels, filled, [names[old] for old in order.index]


st.set_page_config(page_title="Bangkok CCTV", page_icon="🚦", layout="wide")


def style(fig, height, x_title=None, y_title=None):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="",
        legend=dict(orientation="h", y=-0.22, x=0), hovermode="x unified",
        xaxis_title=x_title, yaxis_title=y_title,
    )
    fig.update_xaxes(dtick=3, showgrid=False)
    fig.update_yaxes(rangemode="tozero")
    return fig


def rain_chart(frame):
    table = frame.pivot_table(index="hour", columns="weather", values="vehicles")
    table = table.reindex(range(24))
    fig = px.line(table, markers=True, color_discrete_map=WEATHER_COLORS)
    fig.update_traces(connectgaps=False, hovertemplate="%{y:.1f}")
    return style(fig, 380, "ชั่วโมง", "รถเฉลี่ยต่อภาพ")


st.title("🚦 ถนนกรุงเทพแต่ละแบบรับมือฝนต่างกันอย่างไร")
st.caption("จำนวนรถที่ตรวจพบจากภาพกล้อง CCTV เทียบตามเวลา สภาพฝน และพื้นที่")

det, weather, cameras, is_mock = load_data()
if is_mock:
    st.warning("ข้อมูลจำลอง: ห้ามใช้ตัวเลขหรือกราฟนี้ในสไลด์", icon="⚠️")
det = prepare(det, weather)

with st.sidebar:
    st.header("ตัวกรอง")
    first, last = int(det.hour.min()), int(det.hour.max())
    hour_range = st.slider("ช่วงชั่วโมง", first, last, (first, last))
    day_types = sorted(det.day_type.unique())
    chosen_days = st.pills("ประเภทวัน", day_types, selection_mode="multi", default=day_types)
    conditions = sorted(det.weather.unique())
    chosen_weather = st.pills("สภาพฝน", conditions, selection_mode="multi", default=conditions)
    types = st.pills(
        "ประเภทรถ", VEHICLES, selection_mode="multi", default=VEHICLES, format_func=TYPE_TH.get
    )
    k = st.slider("จำนวนกลุ่มกล้อง", 2, 6, 3)

if not types:
    st.info("เลือกประเภทรถอย่างน้อย 1 อย่าง")
    st.stop()

# จัดกลุ่มจากวันธรรมดา ช่วงที่ไม่ได้ระบุว่าฝนตก ตัวกรองจึงไม่เปลี่ยนกลุ่ม
labels, profile, order = cluster_cameras(det[(det.weather != "ฝนตก") & (det.day_type == "วันธรรมดา")], k)
colors = dict(zip(order, CLUSTER_COLORS))

view = det[det.hour.between(*hour_range) & det.weather.isin(chosen_weather)
           & det.day_type.isin(chosen_days)].copy()
if view.empty:
    st.info("ไม่มีข้อมูลตามตัวกรองนี้")
    st.stop()
view["vehicles"] = view[types].sum(axis=1)

summary = view.groupby("camera_id", as_index=False).vehicles.mean()
summary = summary.merge(cameras, on="camera_id").merge(
    labels, left_on="camera_id", right_index=True, how="left"
)
summary["cluster"] = summary.cluster.fillna("ไม่ได้จัดกลุ่ม")

c1, c2, c3, c4 = st.columns(4)
c1.metric("กล้อง", f"{view.camera_id.nunique():,}", border=True)
c2.metric("ภาพที่วิเคราะห์", f"{view.n.sum():,}", border=True)
c3.metric("รถเฉลี่ยต่อภาพ", f"{view.vehicles.mean():.1f}", border=True)
c4.metric("สัดส่วนกล้อง-ชั่วโมงที่ฝนตก", "รอข้อมูลฝน" if weather is None else f"{(view.weather == 'ฝนตก').mean():.0%}", border=True)

tab_map, tab_time, tab_cam = st.tabs(["🗺️ แผนที่", "📈 รูปแบบและฝน", "📷 รายกล้อง"])

with tab_map:
    st.caption("สี = กลุ่มกล้อง · ขนาดจุด = รถเฉลี่ยต่อภาพ · ชี้ที่จุดเพื่อดูรายละเอียด")
    fig = px.scatter_map(
        summary, lat="latitude", lon="longitude", color="cluster", size="vehicles",
        size_max=18, hover_name="location",
        hover_data={"vehicles": ":.1f", "cluster": True, "latitude": False, "longitude": False},
        labels={"vehicles": "รถเฉลี่ย", "cluster": "กลุ่ม"},
        category_orders={"cluster": order}, color_discrete_map=colors,
        center={"lat": summary.latitude.mean(), "lon": summary.longitude.mean()},
        zoom=11.3, map_style="carto-positron",
    )
    fig.update_layout(
        height=620, margin=dict(l=0, r=0, t=0, b=0), legend_title_text="",
        legend=dict(orientation="h", y=-0.02, x=0),
    )
    st.plotly_chart(fig, height=620)

with tab_time:
    left, right = st.columns(2)
    with left:
        st.subheader("รูปแบบรายชั่วโมงของแต่ละกลุ่ม")
        st.caption("ใช้วันธรรมดา ช่วงที่ไม่ได้ระบุว่าฝนตก · 1.0 = ค่าเฉลี่ยของกล้องนั้น")
        shape = profile.join(labels).groupby("cluster").mean().T
        fig = px.line(shape[order], color_discrete_map=colors)
        st.plotly_chart(style(fig, 380, "ชั่วโมง", "เท่าของค่าเฉลี่ย"))
    with right:
        st.subheader("ฝนตกกับไม่ตก")
        if weather is None:
            st.info("ยังไม่มี weather.csv จึงยังเทียบฝนไม่ได้")
        st.caption("ค่าเฉลี่ยทุกกล้องตามตัวกรอง ยังไม่ได้ควบคุมความต่างของกล้องและวัน")
        st.plotly_chart(rain_chart(view))
    st.dataframe(labels.value_counts().reindex(order).rename("จำนวนกล้อง").rename_axis("กลุ่ม"))

with tab_cam:
    names = dict(zip(cameras.camera_id, cameras.location))
    cam = st.selectbox(
        "เลือกกล้อง", summary.camera_id, format_func=lambda i: f"{i} - {names.get(i, '')}"
    )
    one = view[view.camera_id == cam]
    left, right = st.columns([2, 1])
    with left:
        st.subheader("รถรายชั่วโมง")
        st.plotly_chart(rain_chart(one))
    with right:
        st.subheader("สัดส่วนประเภทรถ")
        share = one[types].sum().rename(index=TYPE_TH).sort_values()
        share = share / max(share.sum(), 1)
        fig = px.bar(x=share.values, y=share.index, orientation="h", text_auto=".0%")
        fig.update_traces(marker_color="#2a78d6", hovertemplate="%{y}: %{x:.1%}<extra></extra>")
        fig.update_layout(
            height=380, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, yaxis_title=None
        )
        fig.update_xaxes(visible=False)
        st.plotly_chart(fig)
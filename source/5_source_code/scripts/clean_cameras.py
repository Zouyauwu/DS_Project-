"""Step 1: clean the camera list (cctv_info.csv) -> cameras.csv.

- drops ip_address (internal network address, not needed and not for publishing)
- fixes English names that are missing or the placeholder "connect BMAcctv"
- tidies whitespace, splits the "TF-XX-NN" traffic code out of the Thai name
- checks ids are unique, coordinates are inside Bangkok, and the number of
  images per camera in the zip matches image_count

Usage: python clean_cameras.py <cctv_info.csv> <cctv_images.zip> <cameras.csv>
"""
import re
import sys
import zipfile
from collections import Counter

import pandas as pd

src, zip_path, dest = sys.argv[1:4]

# Hand-written English names for rows whose source value is missing or wrong
# (translated from the Thai location fields).
MANUAL_EN = {
    915: ("Wong Wian Yai Roundabout", "Wong Wian Yai Roundabout"),
    939: ("Mahatthai Intersection", "Mahatthai Intersection"),
    913: ("S.A.B. Intersection", "S.A.B. Intersection"),
    938: ("Ramkhamhaeng - Rama 9", "Ramkhamhaeng - Rama 9"),
    1589: ("Maen Si Intersection", "Maen Si Intersection"),
    572: ("Borommaratchachonnani Elevated Parallel Road", "Taling Chan on-ramp section"),
}
BANGKOK = dict(lat=(13.45, 14.0), lon=(100.3, 100.95))

d = pd.read_csv(src)
d = d.drop(columns=["ip_address"])
d = d.rename(columns={"location": "name_th", "location_detail": "detail_th",
                      "location_en": "name_en", "location_detail_en": "detail_en"})

def tidy(s):
    return s.str.replace(r"\s+", " ", regex=True).str.strip() if s.dtype == object or s.dtype == "str" else s

for c in ["name_th", "detail_th", "name_en", "detail_en"]:
    d[c] = tidy(d[c])

# "TF-KS-01-วงเวียนใหญ่" -> code "TF-KS-01", name "วงเวียนใหญ่" (also TF2-JJ-V81-..., BR-05-01-...)
code = d["name_th"].str.extract(r"^([A-Z0-9]+(?:-[A-Z0-9]+)+)-(.*)$")
d["traffic_code"] = code[0]
d.loc[code[0].notna(), "name_th"] = code.loc[code[0].notna(), 1]
# note: the source cuts Thai text at a fixed length; use name_en for full names

d["name_en_source"] = "source"
for cam, (name, detail) in MANUAL_EN.items():
    m = d.camera_id == cam
    d.loc[m, ["name_en", "detail_en", "name_en_source"]] = [name, detail, "manual"]
still_bad = d["name_en"].isna() | d["name_en"].str.contains("connect BMA", case=False, na=False)
assert not still_bad.any(), f"English name still missing: {d.loc[still_bad, 'camera_id'].tolist()}"

# checks
assert d.camera_id.is_unique, "duplicate camera_id"
inside = d.latitude.between(*BANGKOK["lat"]) & d.longitude.between(*BANGKOK["lon"])
assert inside.all(), f"coordinates outside Bangkok: {d.loc[~inside, 'camera_id'].tolist()}"
in_zip = Counter(int(i.filename.split("/")[-2]) for i in zipfile.ZipFile(zip_path).infolist()
                 if not i.is_dir())
d["images_in_zip"] = d.camera_id.map(in_zip).fillna(0).astype(int)
mismatch = d[d.images_in_zip != d.image_count]
if len(mismatch):
    print("WARNING image_count differs from zip:", mismatch[["camera_id", "image_count", "images_in_zip"]].to_dict("records"))
missing = set(in_zip) - set(d.camera_id)
assert not missing, f"cameras in zip but not in csv: {missing}"

cols = ["camera_id", "traffic_code", "name_th", "detail_th", "name_en", "detail_en",
        "name_en_source", "latitude", "longitude", "image_count", "images_in_zip"]
d[cols].sort_values("camera_id").to_csv(dest, index=False, encoding="utf-8-sig")
print(f"cameras: {len(d)} rows -> {dest}; manual English names: {len(MANUAL_EN)}; "
      f"traffic codes split: {d.traffic_code.notna().sum()}; count mismatches: {len(mismatch)}")

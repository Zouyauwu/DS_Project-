"""Pick a reproducible test sample: 50 images per condition, one per camera."""
import sys, zipfile, re, io, random, csv, os
from PIL import Image, ImageStat

zip_path, out = sys.argv[1], sys.argv[2]
# rain / dry hours follow Open-Meteo precipitation for central Bangkok
CONDITIONS = {
    "day_dry":    ("20260826", {"09", "10", "11"}),
    "day_rain":   ("20260829", {"14", "15", "16"}),
    "night_dry":  ("20260826", {"19", "20"}),
    "night_rain": ("20260831", {"19", "20"}),
}
random.seed(42)
z = zipfile.ZipFile(zip_path)
items = [i for i in z.infolist() if not i.is_dir()]
rows = []
for cond, (date, hours) in CONDITIONS.items():
    by_cam = {}
    for i in items:
        m = re.search(r"_(\d{8})_(\d{2})\d{4}\.jpg$", i.filename)
        if m and m[1] == date and m[2] in hours:
            by_cam.setdefault(i.filename.split("/")[-2], []).append(i)
    cams = random.sample(sorted(by_cam), len(by_cam))
    n = 0
    for cam in cams:
        i = random.choice(by_cam[cam])
        data = z.read(i)
        if ImageStat.Stat(Image.open(io.BytesIO(data)).convert("L")).stddev[0] < 5:
            continue  # blank placeholder frame
        name = f"{cond}_{cam}_{i.filename[-19:-4]}.jpg"
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
        rows.append((name, cond, cam))
        n += 1
        if n == 50:
            break
    print(cond, n)
with open(os.path.join(out, "..", "sample_index.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "condition", "camera_id"]); w.writerows(rows)

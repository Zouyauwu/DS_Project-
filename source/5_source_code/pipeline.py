"""End-to-end Data Engineering workflow for the Bangkok CCTV project.

Runs each step in order and skips a step when its outputs are newer than its
inputs and its script (like `make`), so re-running is cheap and safe.
Every run is logged to outputs/pipeline.log.

    python pipeline.py              # run what is out of date
    python pipeline.py --force      # rerun everything (except the label set)
    python pipeline.py --only clean_detections
    python pipeline.py --list

The hand-count label set is never rebuilt automatically, so filled-in sheets
are not overwritten; delete labels/ to make a new one.
"""
import argparse
import logging
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
P = lambda *x: os.path.join(ROOT, *x)  # noqa: E731
PY = sys.executable

RAW_ZIP = P("data", "zip", "cctv_images.zip")
RAW_INFO = P("data", "info", "cctv_info.csv")
CAMERAS = P("data", "processed", "cameras.csv")
DETECTIONS = P("data", "processed", "detections.csv")
DET_CLEAN = P("data", "processed", "detections_clean.csv")
CAM_HOUR = P("data", "processed", "camera_hour.csv")
WEIGHTS = P("weights", "yolo11m.pt")

STEPS = [
    dict(name="clean_cameras", script="clean_cameras.py",
         inputs=[RAW_INFO, RAW_ZIP], outputs=[CAMERAS],
         args=[RAW_INFO, RAW_ZIP, CAMERAS]),
    dict(name="detect_vehicles", script="run_yolo.py",
         inputs=[RAW_ZIP, WEIGHTS], outputs=[DETECTIONS],
         args=[RAW_ZIP, WEIGHTS, DETECTIONS],
         # run_yolo.py resumes on its own; treat a complete file as up to date
         done=lambda: _rows(DETECTIONS) >= _zip_images()),
    dict(name="clean_detections", script="clean_detections.py",
         inputs=[DETECTIONS, CAMERAS, RAW_ZIP], outputs=[DET_CLEAN, CAM_HOUR],
         args=[DETECTIONS, CAMERAS, RAW_ZIP, P("data", "processed")]),
    dict(name="make_label_set", script="make_label_set.py",
         inputs=[DET_CLEAN], outputs=[P("labels", "key.csv")],
         args=[DET_CLEAN, RAW_ZIP, P("labels")],
         done=lambda: os.path.exists(P("labels", "key.csv"))),
    dict(name="quality_report", script="quality_report.py",
         inputs=[DET_CLEAN, CAM_HOUR], outputs=[P("outputs", "data_quality.md")],
         args=[DET_CLEAN, CAM_HOUR, P("outputs")]),
    dict(name="evaluate_labels", script="evaluate_labels.py", optional=True,
         inputs=[P("labels", "manual_counts_A.csv"), P("labels", "manual_counts_B.csv")],
         outputs=[P("outputs", "yolo_accuracy.csv")],
         args=[P("labels"), P("outputs", "yolo_accuracy.csv")]),
]


def _rows(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def _zip_images():
    import zipfile
    return sum(not i.is_dir() for i in zipfile.ZipFile(RAW_ZIP).infolist())


def up_to_date(step):
    if "done" in step:
        return step["done"]()
    if not all(os.path.exists(o) for o in step["outputs"]):
        return False
    newest_in = max(os.path.getmtime(x) for x in [*step["inputs"], P("scripts", step["script"])]
                    if os.path.exists(x))
    return min(os.path.getmtime(o) for o in step["outputs"]) >= newest_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    for d in ["data/processed", "outputs", "labels", ".yolo"]:
        os.makedirs(P(d), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.FileHandler(P("outputs", "pipeline.log"), encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger()
    env = {**os.environ, "YOLO_CONFIG_DIR": P(".yolo")}

    for step in STEPS:
        name = step["name"]
        if a.list:
            print(f"{name:18} {'up to date' if up_to_date(step) else 'needs run'}")
            continue
        if a.only and name != a.only:
            continue
        if step.get("optional") and not all(os.path.exists(i) for i in step["inputs"]):
            log.info(f"[skip] {name}: inputs not ready")
            continue
        forced = (a.force and name != "make_label_set") or a.only == name
        if up_to_date(step) and not forced:
            log.info(f"[skip] {name}: up to date")
            continue
        log.info(f"[run ] {name}")
        t = time.time()
        r = subprocess.run([PY, "-I", P("scripts", step["script"]), *step["args"]], env=env)
        if r.returncode:
            if step.get("optional"):
                log.info(f"[warn] {name} failed (optional), continuing")
                continue
            log.error(f"[fail] {name} exit {r.returncode}")
            sys.exit(r.returncode)
        log.info(f"[done] {name} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()

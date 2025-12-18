import os
import uuid
import shutil
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path

from pipeline.vehicle_tracker import VehicleTracker
from pipeline.helmet_detector import HelmetDetector
from pipeline.weapon_detector import WeaponDetector
from pipeline.fight_detector import FightDetector
from pipeline.event_manager import EventManager

from utils.config import OUTPUT_DIR
from utils.csv_logger import init_csv, log_event
from utils.dedup import EventDeduplicator
from utils.drawing import draw_box

os.environ["YOLO_CONFIG_DIR"] = "/tmp/Ultralytics"

app = FastAPI(title="Kakinada Traffic AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR.mkdir(exist_ok=True)

vehicle_tracker = VehicleTracker()
helmet_detector = HelmetDetector()
weapon_detector = WeaponDetector()
fight_detector = FightDetector()
event_manager = EventManager()
dedup = EventDeduplicator()

@app.get("/")
def health():
    return {"status": "running"}

@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):
    if not file.filename.endswith((".mp4", ".avi", ".mov", ".mkv")):
        raise HTTPException(400, "Unsupported format")

    run_id = str(uuid.uuid4())[:8]
    input_path = OUTPUT_DIR / f"in_{run_id}.mp4"
    output_path = OUTPUT_DIR / f"out_{run_id}.mp4"
    csv_path = OUTPUT_DIR / f"events_{run_id}.csv"

    with open(input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    init_csv(csv_path)
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        tracks = vehicle_tracker.process_frame(frame)

        for t in tracks:
            events = event_manager.fuse(
                t,
                helmet_detector.check(frame, t),
                weapon_detector.check(frame, t),
                fight_detector.check(frame, t),
            )

            for ev in events:
                key = f"{t['track_id']}-{ev['type']}"
                if dedup.allow(key):
                    log_event(csv_path, [
                        frame_id, ev["type"], t["track_id"],
                        ev["confidence"], ev["details"]
                    ])
                draw_box(frame, t["bbox"], ev["label"], ev["color"])

        writer.write(frame)

    cap.release()
    writer.release()

    return {
        "video": f"/download/video/{output_path.name}",
        "csv": f"/download/csv/{csv_path.name}"
    }

@app.get("/download/video/{name}")
def get_video(name: str):
    return FileResponse(OUTPUT_DIR / name)

@app.get("/download/csv/{name}")
def get_csv(name: str):
    return FileResponse(OUTPUT_DIR / name)

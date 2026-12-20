from pathlib import Path
import os
import math
import json, shutil, uuid, time
from typing import Optional
import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from .speed import SpeedCheck
from .safety_checks import edgevision_flags, helmet_flags, load_detector, load_edgevision_pilot, rider_flags, seatbelt_flag
from .penalties import evidence_penalty_label, penalty_reference

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime" / "matplotlib"))
UPLOADS = ROOT / "uploads"
RESULTS = ROOT / "results"
UPLOADS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

app = FastAPI(title="TrafficVision AI Prototype")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

# COCO class IDs used by common YOLO models
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
TRAVEL_DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

def load_model():
    try:
        from ultralytics import YOLO
        return YOLO("yolov8n.pt")
    except Exception:
        return None

@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/api/status")
def status():
    return {"ok": True, "model": "YOLOv8n" if load_model() else "unavailable",
            "note": "First model initialization may download weights."}

@app.post("/api/analyze")
async def analyze(video: UploadFile = File(...), sample_seconds: float = Form(1.0),
                  travel_direction: Optional[str] = Form(None),
                  speed_axis: Optional[str] = Form(None), speed_line_1: Optional[float] = Form(None),
                  speed_line_2: Optional[float] = Form(None), speed_distance_m: Optional[float] = Form(None),
                  speed_limit_kmh: Optional[float] = Form(None),
                  driver_view: bool = Form(False), edgevision_pilot: Optional[bool] = Form(None)):
    extension = Path(video.filename or "").suffix.lower()
    is_image = extension in IMAGE_EXTENSIONS
    checkpoint = ("edgevision-full" if (ROOT / "models" / "edgevision-full.pt").is_file() else
                  "joint-helmet-full" if (ROOT / "models" / "joint-helmet-full.pt").is_file() else
                  "edgevision-1000" if is_image and (ROOT / "models" / "edgevision-1000.pt").is_file()
                  else "edgevision-pilot")
    if edgevision_pilot is None:
        edgevision_pilot = is_image and (ROOT / "models" / f"{checkpoint}.pt").is_file()
    if not is_image and extension not in VIDEO_EXTENSIONS:
        raise HTTPException(400, "Upload a supported photo or video.")
    if is_image:
        travel_direction = speed_axis = None
    if not math.isfinite(sample_seconds) or not 0.5 <= sample_seconds <= 10:
        raise HTTPException(400, "Sampling interval must be between 0.5 and 10 seconds.")
    if travel_direction and travel_direction not in (*TRAVEL_DIRECTIONS, "auto"):
        raise HTTPException(400, "Select a valid travel direction.")
    speed = None
    if speed_axis:
        calibration = (speed_line_1, speed_line_2, speed_distance_m, speed_limit_kmh)
        if (speed_axis not in ("x", "y")
                or not all(value is not None and math.isfinite(value) for value in calibration)
                or not 0 < speed_line_1 < speed_line_2 < 100
                or not 0 < speed_distance_m <= 1000 or not 0 < speed_limit_kmh <= 300):
            raise HTTPException(400, "Enter two increasing marker percentages, a measured distance and a valid speed limit.")
        speed = SpeedCheck(int(speed_axis == "y"), (speed_line_1 / 100, speed_line_2 / 100),
                           speed_distance_m, speed_limit_kmh)
    job = uuid.uuid4().hex[:10]
    path = UPLOADS / f"{job}_{Path(video.filename).name}"
    with path.open("wb") as out:
        shutil.copyfileobj(video.file, out)
    image = cv2.imread(str(path)) if is_image else None
    cap = None if is_image else cv2.VideoCapture(str(path))
    if (is_image and image is None) or (cap is not None and not cap.isOpened()):
        if cap is not None:
            cap.release()
        path.unlink(missing_ok=True)
        raise HTTPException(400, "Could not read this image or video.")
    source_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else 0
    valid_fps = math.isfinite(source_fps) and source_fps > 0
    fps = source_fps if valid_fps else 25
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) if cap is not None else 0
    duration = frame_count / fps if fps else 0
    interval = max(1, int(fps * sample_seconds))
    model = load_model()
    safety_status = {"riders": "unavailable", "helmets": "unavailable",
                     "seatbelt": "unavailable" if driver_view else "needs_driver_view"}
    helmet_detector = checkpoint.replace("-", "_") if edgevision_pilot else "current"
    safety_detectors = {}
    for name in (("riders", "helmets", "seatbelt") if driver_view else ("riders", "helmets")):
        try:
            detector = load_edgevision_pilot(checkpoint) if name == "helmets" and edgevision_pilot else load_detector(name)
            if detector:
                safety_detectors[name] = detector
                safety_status[name] = "completed"
        except Exception as error:
            print(f"Could not initialize {name} detector: {error}")
    previews, total = [], 0
    violations, track_starts, flagged_tracks = [], {}, set()
    auto_direction = travel_direction == "auto"
    track_ends = {}
    motion_evidence = set()
    direction = TRAVEL_DIRECTIONS.get(travel_direction)
    tracking = bool(auto_direction or direction or (speed and valid_fps))
    tracking_interval = max(1, round(fps / (10 if speed and valid_fps else 5)))
    tracking_failed = False
    frame_no = 0
    while True:
        ok, frame = cap.read() if cap is not None else (frame_no == 0, image)
        if not ok: break
        evidence_due = frame_no % interval == 0
        tracking_due = tracking and frame_no % tracking_interval == 0
        if evidence_due or tracking_due:
            stamp = frame_no / fps if fps else 0
            found, frame_violations = [], []
            auto_evidence_due = False
            if model:
                try:
                    options = dict(verbose=False, conf=0.35, imgsz=640)
                    if tracking and not tracking_failed:
                        result = model.track(frame, persist=True, tracker="bytetrack.yaml", **options)[0]
                    else:
                        result = model.predict(frame, **options)[0]
                    for box in result.boxes:
                        cls = int(box.cls[0])
                        if cls in VEHICLE_CLASSES:
                            xyxy = [round(float(x), 1) for x in box.xyxy[0].tolist()]
                            found.append({"type": VEHICLE_CLASSES[cls], "confidence": round(float(box.conf[0]), 3), "box": xyxy})
                            if tracking and box.id is not None:
                                track_id = int(box.id[0])
                                found[-1]["track_id"] = track_id
                                height, width = frame.shape[:2]
                                position = ((xyxy[0] + xyxy[2]) / (2 * width), xyxy[3] / height)
                                if speed and valid_fps:
                                    event = speed.observe(track_id, position, stamp)
                                    if event:
                                        frame_violations.append(dict(event, track_id=track_id,
                                                                     vehicle=VEHICLE_CLASSES[cls]))
                                if auto_direction:
                                    first_time, first_position = track_starts.setdefault(track_id, (stamp, position))
                                    track_ends[track_id] = (stamp, position, VEHICLE_CLASSES[cls])
                                    if (track_id not in motion_evidence and stamp - first_time >= 0.8
                                            and max(abs(a - b) for a, b in zip(position, first_position)) >= 0.10):
                                        motion_evidence.add(track_id)
                                        auto_evidence_due = True
                                if not direction:
                                    continue
                                start_time, start = track_starts.setdefault(track_id, (stamp, position))
                                dx, dy = position[0] - start[0], position[1] - start[1]
                                along = dx * direction[0] + dy * direction[1]
                                across = dx * direction[1] - dy * direction[0]
                                if (track_id not in flagged_tracks and stamp - start_time >= 0.8
                                        and -along >= 0.10 and -along >= 1.5 * abs(across)):
                                    flagged_tracks.add(track_id)
                                    frame_violations.append({
                                        "rule": "wrong_way_travel", "track_id": track_id,
                                        "vehicle": VEHICLE_CLASSES[cls], "start_time": round(start_time, 2),
                                        "time": round(stamp, 2),
                                    })
                except Exception:
                    tracking_failed = tracking
            if evidence_due:
                for name, detector in list(safety_detectors.items()):
                    try:
                        if name == "riders":
                            flags = [flag for flag in rider_flags(detector, frame)
                                     if flag["rule"] != "helmet" or
                                     (not edgevision_pilot and "helmets" not in safety_detectors)]
                        elif name == "helmets":
                            flags = (edgevision_flags(detector, frame, checkpoint) if edgevision_pilot else
                                     list(helmet_flags(detector, frame, found)))
                        else:
                            flag = seatbelt_flag(detector, frame)
                            flags = [flag] if flag else []
                        frame_violations.extend(dict(flag, time=round(stamp, 2),
                                                     vehicle="driver" if name == "seatbelt" else "motorcycle")
                                                for flag in flags)
                    except Exception as error:
                        print(f"{name} detection failed: {error}")
                        safety_status[name] = "incomplete"
                        del safety_detectors[name]
            if not evidence_due and not frame_violations and not auto_evidence_due:
                frame_no += 1
                continue
            total += len(found)
            speed_flags = {event["track_id"] for event in frame_violations if event["rule"] == "speeding"}
            if speed and valid_fps:
                height, width = frame.shape[:2]
                for line in speed.lines:
                    if speed.axis == 0:
                        start, end = (round(line * width), 0), (round(line * width), height - 1)
                    else:
                        start, end = (0, round(line * height)), (width - 1, round(line * height))
                    cv2.line(frame, start, end, (235, 175, 50), 2)
            # Save a small annotated frame for reviewer evidence
            for item in found:
                x1,y1,x2,y2 = map(int, item["box"])
                flagged = item.get("track_id") in flagged_tracks
                speeding = item.get("track_id") in speed_flags
                color = (40, 75, 235) if flagged or speeding else (30, 190, 80)
                label = f'{item["type"]} {item["confidence"]:.2f}'
                if flagged:
                    label += f' #{item["track_id"]} wrong way?'
                if speeding:
                    label += " speeding?"
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame, label, (x1,max(20,y1-7)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
            for event in frame_violations:
                if "box" in event:
                    x1, y1, x2, y2 = event["box"]
                    color = (40, 75, 235)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, event["rule"].replace("_", " ") + "?", (x1, max(20, y1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
            fine_labels = list(dict.fromkeys(evidence_penalty_label(event) for event in frame_violations))
            if fine_labels:
                height, width = frame.shape[:2]
                shown = fine_labels[:3]
                line_height = 24
                banner_height = line_height * len(shown) + 8
                top = max(0, height - banner_height)
                cv2.rectangle(frame, (0, top), (width - 1, height - 1), (8, 12, 8), -1)
                for index, label in enumerate(shown):
                    text = "Possible penalty - " + label
                    cv2.putText(frame, text[:120], (10, top + 20 + index * line_height),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (190, 255, 69), 1, cv2.LINE_AA)
                if len(fine_labels) > len(shown):
                    cv2.putText(frame, "More in analysis report", (10, height - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, .4, (190, 255, 69), 1, cv2.LINE_AA)
            image_name = f"{job}_{len(previews)}.jpg"
            cv2.imwrite(str(RESULTS / image_name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            for violation in frame_violations:
                violation["image"] = f"/api/frame/{image_name}"
                violations.append(violation)
            previews.append({"time": round(stamp, 2), "image": f"/api/frame/{image_name}", "vehicles": found})
        frame_no += 1
    if cap is not None:
        cap.release()
    inferred_direction = None
    if auto_direction and not tracking_failed:
        motions = {}
        for track_id, (end_time, end, vehicle) in track_ends.items():
            start_time, start = track_starts[track_id]
            dx, dy = end[0] - start[0], end[1] - start[1]
            if end_time - start_time < 0.8 or max(abs(dx), abs(dy)) < 0.10:
                continue
            if abs(dx) >= 1.5 * abs(dy):
                motion = "right" if dx > 0 else "left"
            elif abs(dy) >= 1.5 * abs(dx):
                motion = "down" if dy > 0 else "up"
            else:
                continue
            motions[track_id] = (motion, start_time, end_time, vehicle)
        votes = {name: 0 for name in TRAVEL_DIRECTIONS}
        for motion, *_ in motions.values():
            votes[motion] += 1
        majority = max(votes, key=votes.get)
        if votes[majority] >= 3 and votes[majority] >= 0.75 * len(motions):
            inferred_direction = majority
            vx, vy = TRAVEL_DIRECTIONS[majority]
            for track_id, (motion, start_time, _, vehicle) in motions.items():
                mx, my = TRAVEL_DIRECTIONS[motion]
                if vx * mx + vy * my != -1:
                    continue
                evidence = [frame for frame in previews
                            if any(item.get("track_id") == track_id for item in frame["vehicles"])]
                if evidence:
                    violations.append({"rule": "wrong_way_travel", "track_id": track_id,
                                       "vehicle": vehicle, "start_time": round(start_time, 2),
                                       "time": evidence[-1]["time"], "image": evidence[-1]["image"],
                                       "direction_source": "inferred"})
    report = {
        "job_id": job, "filename": video.filename, "duration_seconds": round(duration, 2),
        "media_type": "image" if is_image else "video",
        "sample_interval_seconds": sample_seconds, "sampled_frames": len(previews),
        "vehicle_detections": total, "model_available": model is not None,
        "frames": previews,
        "travel_direction": travel_direction or None,
        "inferred_direction": inferred_direction,
        "wrong_way_check": ("disabled" if not (direction or auto_direction) else
                            "unavailable" if not model else
                            "incomplete" if tracking_failed else
                            "uncertain" if auto_direction and not inferred_direction else "completed"),
        "violations": violations,
        "safety_checks": safety_status,
        "helmet_detector": helmet_detector,
        "speed_check": {"status": ("disabled" if not speed else
                                   "unavailable" if not model or not valid_fps else
                                   "incomplete" if tracking_failed else "completed"),
                        "vehicles_measured": len(speed.measured) if speed else 0,
                        "calibration": ({"axis": speed_axis, "marker_percent": [speed_line_1, speed_line_2],
                                         "distance_m": speed.distance_m, "limit_kmh": speed.limit_kmh}
                                        if speed else None)},
        "review_notice": "Automated detections are suggestions only. Review every frame; this prototype does not establish a traffic offence or issue an official challan."
    }
    for event in violations:
        event["penalty_reference"] = penalty_reference(event)
    (RESULTS / f"{job}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

@app.get("/api/frame/{name}")
def get_frame(name: str):
    safe = Path(name).name
    file = RESULTS / safe
    if not file.exists(): raise HTTPException(404, "Frame not found")
    return FileResponse(file, media_type="image/jpeg")

@app.get("/api/report/{job}")
def get_report(job: str):
    file = RESULTS / f"{Path(job).name}.json"
    if not file.exists(): raise HTTPException(404, "Report not found")
    return FileResponse(file, media_type="application/json", filename=f"trafficvision-{job}.json")

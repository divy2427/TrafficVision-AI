import ast
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
RIDER_RULES = {
    "withouthelmet": "helmet",
    "morethantwopersons": "motorcycle_passengers",
    "usingmobile": "handheld_device",
}


def normalize(name):
    return "".join(character for character in name.lower() if character.isalnum())


@lru_cache(maxsize=3)
def load_detector(name):
    path = MODEL_DIR / f"{name}.onnx"
    if not path.is_file():
        return None
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
    return session, {int(index): normalize(label) for index, label in names.items()}


def predict(session, image):
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255
    return session.run(None, {session.get_inputs()[0].name: tensor})[0]


def detect_flags(detector, frame, rules, threshold, size=640):
    session, names = detector
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
    top, left = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    image = np.full((size, size, 3), 114, dtype=np.uint8)
    image[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    output = predict(session, image)[0]
    if size == 320:
        for x1, y1, x2, y2, score, index in output:
            rule = rules.get(names.get(int(index)))
            if rule and score >= threshold:
                corners = [(x1 - left) / scale, (y1 - top) / scale,
                           (x2 - left) / scale, (y2 - top) / scale]
                yield {"rule": rule, "confidence": round(float(score), 3),
                       "box": [round(float(np.clip(value, 0, bound))) for value, bound in
                               zip(corners, (width - 1, height - 1, width - 1, height - 1))]}
        return
    rows = output.T
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), classes + 4]
    for index, label in names.items():
        rule = rules.get(label)
        if not rule:
            continue
        candidates = rows[(classes == index) & (scores >= threshold)]
        boxes = candidates[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        for selected in cv2.dnn.NMSBoxes(boxes.tolist(), candidates[:, index + 4].tolist(), threshold, 0.45):
            x, y, w, h = boxes[selected]
            corners = [(x - left) / scale, (y - top) / scale,
                       (x + w - left) / scale, (y + h - top) / scale]
            yield {"rule": rule, "confidence": round(float(candidates[selected, index + 4]), 3),
                   "box": [round(float(np.clip(value, 0, bound))) for value, bound in
                           zip(corners, (width - 1, height - 1, width - 1, height - 1))]}


def rider_flags(detector, frame):
    return detect_flags(detector, frame, RIDER_RULES, 0.55)


@lru_cache(maxsize=2)
def load_edgevision_pilot(checkpoint="edgevision-pilot"):
    from ultralytics import YOLO

    path = MODEL_DIR / f"{checkpoint}.pt"
    return YOLO(str(path)) if path.is_file() else None


def edgevision_flags(detector, frame, checkpoint="edgevision-pilot"):
    options = dict(classes=[1], device="cpu", verbose=False)
    # The held-out NoHelmet F1 curve peaks near 0.12 for this checkpoint.
    result = detector.predict(frame, imgsz=640, conf=0.12, **options)[0]
    if checkpoint in {"edgevision-1000", "edgevision-full", "joint-helmet-full"} and not len(result.boxes) and max(frame.shape[:2]) <= 320:
        result = detector.predict(frame, imgsz=320, conf=0.55, **options)[0]
    return [
        {"rule": "helmet", "confidence": round(box.conf.item(), 3),
         "box": [round(value) for value in box.xyxy[0].tolist()], "detector": checkpoint.replace("-", "_")}
        for box in result.boxes
    ]


def helmet_flags(detector, frame, vehicles):
    height, width = frame.shape[:2]
    for vehicle in vehicles:
        if vehicle["type"] != "motorcycle":
            continue
        x1, y1, x2, y2 = vehicle["box"]
        bike_width, bike_height = x2 - x1, y2 - y1
        if min(bike_width, bike_height) < 45:
            continue
        left = max(0, round(x1 - .35 * bike_width))
        top = max(0, round(y1 - 1.25 * bike_height))
        right = min(width, round(x2 + .35 * bike_width))
        bottom = min(height, round(y2))
        crop = frame[top:bottom, left:right]
        for flag in detect_flags(detector, crop, {"nohelmet": "helmet"}, 0.55, size=320):
            a, b, c, d = flag["box"]
            flag["box"] = [a + left, b + top, c + left, d + top]
            yield flag


def seatbelt_flag(detector, frame):
    session, names = detector
    height, width = frame.shape[:2]
    side = min(height, width)
    if side < 224:
        return None
    x, y = (width - side) // 2, (height - side) // 2
    image = cv2.resize(frame[y:y + side, x:x + side], (224, 224))
    scores = predict(session, image)[0]
    index = int(scores.argmax())
    confidence = float(scores[index])
    if names[index] == "noseatbelt" and confidence >= 0.85:
        return {"rule": "seat_belt", "confidence": round(confidence, 3),
                "box": [x, y, x + side - 1, y + side - 1]}
    return None

"""Evaluate the bundled helmet detector on a labeled YOLO val or test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "edgevision-full.pt"
EXPECTED_CLASSES = {0: "BikeWithRider", 1: "NoHelmet", 2: "Helmet"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="YOLO dataset YAML with labeled val/test splits")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Checkpoint to evaluate")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu, 0, 0,1, etc.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "helmet-evaluation")
    args = parser.parse_args()

    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    if not model_path.is_file():
        raise SystemExit(f"Checkpoint not found: {model_path}")

    model = YOLO(str(model_path))
    actual = {int(index): name for index, name in model.names.items()}
    if actual != EXPECTED_CLASSES:
        raise SystemExit(f"Unexpected checkpoint classes: {actual}")

    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(args.output.parent),
        name=args.output.name,
        exist_ok=True,
        verbose=True,
    )
    box = metrics.box
    per_class = {}
    for position, class_id in enumerate(box.ap_class_index):
        class_id = int(class_id)
        per_class[actual[class_id]] = {
            "class_id": class_id,
            "precision": float(box.p[position]),
            "recall": float(box.r[position]),
            "map50": float(box.ap50[position]),
            "map50_95": float(box.ap[position]),
        }

    report = {
        "model": model_path.name,
        "evaluation_split": args.split,
        "image_size": args.imgsz,
        "overall": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "map50": float(box.map50),
            "map50_95": float(box.map),
        },
        "per_class": per_class,
        "plots": [
            "PR_curve.png",
            "P_curve.png",
            "R_curve.png",
            "F1_curve.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
        ],
        "note": "These metrics describe the supplied split; only an untouched split is held-out evidence.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved metrics: {report_path}")
    print(f"Saved plots:   {metrics.save_dir}")


if __name__ == "__main__":
    main()

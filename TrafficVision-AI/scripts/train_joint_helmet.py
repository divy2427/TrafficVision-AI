"""Fine-tune the bundled joint helmet checkpoint on prepared YOLO data."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
BASE_CHECKPOINT = ROOT / "models" / "edgevision-full.pt"
DEPLOY_CHECKPOINT = ROOT / "models" / "edgevision-full.pt"
EXPECTED_CLASSES = {0: "BikeWithRider", 1: "NoHelmet", 2: "Helmet"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared dataset.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--base", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "joint-helmet")
    parser.add_argument("--deploy", action="store_true", help="Replace bundled checkpoint with best.pt after training")
    args = parser.parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Dataset YAML not found: {args.data}")
    if not args.base.is_file():
        raise SystemExit(f"Base checkpoint not found: {args.base}")

    model = YOLO(str(args.base.resolve()))
    actual = {int(index): name for index, name in model.names.items()}
    if actual != EXPECTED_CLASSES:
        raise SystemExit(f"Unexpected checkpoint classes: {actual}")
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=2,
        patience=max(8, args.epochs // 3),
        close_mosaic=5,
        project=str(args.output.parent.resolve()),
        name=args.output.name,
        exist_ok=True,
        seed=42,
        deterministic=True,
    )
    best = args.output / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"Training finished without a best checkpoint at {best}")
    print(f"Best checkpoint: {best}")
    if args.deploy:
        shutil.copy2(best, DEPLOY_CHECKPOINT)
        print(f"Updated app checkpoint: {DEPLOY_CHECKPOINT}")
    else:
        print("Review validation results, then rerun with --deploy to update the app checkpoint.")


if __name__ == "__main__":
    main()
